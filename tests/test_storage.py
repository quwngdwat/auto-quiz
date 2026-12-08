import json
import time

from autoquiz.storage.cache import TTLCache
from autoquiz.storage.config_store import load_cfg, save_cfg
from autoquiz.storage.history_store import TIME_FORMAT, HistoryStore
from autoquiz.storage.metrics import Metrics
from autoquiz.storage.secrets import SecretStore


class Vault:
    def __init__(self, broken=False):
        self.data, self.broken = {}, broken

    def get_password(self, service, name):
        return self.data.get((service, name))

    def set_password(self, service, name, value):
        if self.broken:
            raise OSError("locked")
        self.data[service, name] = value

    def delete_password(self, service, name):
        del self.data[service, name]


def test_config_roundtrip_and_damage(tmp_path):
    path = str(tmp_path / "c.json")
    assert load_cfg(path) == {}
    save_cfg({"a": 1}, path)
    assert load_cfg(path) == {"a": 1}
    save_cfg({"roi": [0.1, 0.2, 0.9, 0.8]}, path)
    assert load_cfg(path)["region"] == [0.1, 0.2, 0.9, 0.8]
    save_cfg({"roi": {"left": 10, "top": 20, "width": 300, "height": 200}}, path)
    assert load_cfg(path)["region"] == {"left": 10, "top": 20, "width": 300, "height": 200}
    for bad in ("{", "[1]"):
        (tmp_path / "c.json").write_text(bad)
        assert load_cfg(path) == {}


def test_dotenv_fast_timeout_and_dpi_region_helpers(monkeypatch, tmp_path):
    from autoquiz.capture.screen import get_dpi_scale, normalize_region_rect
    from autoquiz.core.config import fast_timeout, load_dotenv, normalize_ollama_base, ollama_base

    assert load_dotenv(str(tmp_path / "missing.env")) == {}
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\nOLLAMA_HOST="http://localhost:11435/"\nexport AUTOQUIZ_FAST_TIMEOUT=4.5 # clamp check\nOS_WIN=from_dotenv\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("OS_WIN", "from_os")
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.delenv("AUTOQUIZ_FAST_TIMEOUT", raising=False)
    loaded = load_dotenv(str(env_file))
    assert loaded["OLLAMA_HOST"] == "http://localhost:11435/"
    assert ollama_base() == "http://localhost:11435"
    assert normalize_ollama_base("192.168.1.2:11434/") == "http://192.168.1.2:11434"
    assert fast_timeout() == 4.5
    monkeypatch.setenv("AUTOQUIZ_FAST_TIMEOUT", "not-a-float")
    assert fast_timeout() == 5.0
    import os

    assert os.environ["OS_WIN"] == "from_os"
    assert get_dpi_scale((1280, 720), (1920, 1080)) == (1.5, 1.5)
    mon = {"left": 0, "top": 0, "width": 1920, "height": 1080}
    assert normalize_region_rect([0.25, 0.5, 0.75, 1.0], mon) == {"left": 480, "top": 540, "width": 960, "height": 540}
    assert normalize_region_rect([100, 100, 500, 400], mon, (1.5, 1.5)) == {"left": 150, "top": 150, "width": 600, "height": 450}
    assert normalize_region_rect({"left": 100, "top": 50, "width": 400, "height": 300}, mon) == {"left": 100, "top": 50, "width": 400, "height": 300}


def test_keys_move_out_of_the_config():
    cfg, vault = {"api_key": "secret-1"}, Vault()
    store = SecretStore(cfg, vault)
    assert store.secure and store.migrate(["api_key", "gemini_key"]) == 1
    assert cfg == {} and store.get("api_key") == "secret-1"
    assert store.set("api_key", "") and store.get("api_key") == ""
    assert store.set("api_key", "")  # removing twice is fine


def test_a_key_is_never_lost_when_the_vault_fails():
    cfg = {"api_key": "secret-1"}
    store = SecretStore(cfg, Vault(broken=True))
    assert store.migrate(["api_key"]) == 0 and cfg["api_key"] == "secret-1"


def test_without_a_vault(monkeypatch):
    cfg = {}
    store = SecretStore(cfg)
    assert not store.secure and store.migrate(["k"]) == 0
    assert store.set("k", " v ") is False and cfg == {"k": "v"}
    store.set("k", "")
    monkeypatch.setenv("SOME_KEY", "from-env")
    assert store.get_saved("k") == ""
    assert store.get("k", "SOME_KEY") == "from-env"


def test_data_dir_and_one_time_migration(monkeypatch, tmp_path):
    from autoquiz import main
    from autoquiz.core.config import CONFIG_FILE, HISTORY_FILE, METRICS_FILE, data_dir

    app_data = tmp_path / "roaming"
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    monkeypatch.setenv("APPDATA", str(app_data))
    (legacy / CONFIG_FILE).write_text('{"hotkey": "f8"}', encoding="utf-8")
    (legacy / HISTORY_FILE).write_text('{"final": "1) a"}\n', encoding="utf-8")
    (legacy / METRICS_FILE).write_text('{"p/m": {"ok": 1}}', encoding="utf-8")
    monkeypatch.chdir(legacy)

    target = main.use_data_dir()
    assert target == data_dir() and target.endswith("AutoSolve")
    assert (app_data / "AutoSolve" / CONFIG_FILE).exists()
    assert not (legacy / CONFIG_FILE).exists()
    # Second call will not overwrite destination if another legacy file appears
    (legacy / CONFIG_FILE).write_text('{"hotkey": "f1"}', encoding="utf-8")
    main.migrate_legacy_files(str(legacy), target)
    assert '"f8"' in (app_data / "AutoSolve" / CONFIG_FILE).read_text(encoding="utf-8")


def test_failed_vault_update_or_delete_never_falls_back_to_stale_vault_key():
    vault = Vault(broken=False)
    vault.set_password("auto-solve", "api_key", "old-leaked-key")
    cfg: dict[str, str] = {}
    store = SecretStore(cfg, vault)
    assert store.get_saved("api_key") == "old-leaked-key"

    # Vault breaks during update -> new key in cfg takes precedence over stale vault entry
    vault.broken = True
    assert store.set("api_key", "new-replacement-key") is False
    assert store.get_saved("api_key") == "new-replacement-key"
    assert store.get("api_key") == "new-replacement-key"

    # Vault breaks during delete -> "" tombstone blocks stale vault key from coming back
    def broken_delete(service, name):
        raise OSError("locked")

    vault.delete_password = broken_delete  # type: ignore[method-assign]
    assert store.set("api_key", "") is False
    assert store.get_saved("api_key") == ""
    assert store.get("api_key") == ""


def row(days_ago):
    return {"t": time.strftime(TIME_FORMAT, time.localtime(time.time() - days_ago * 86400)), "d": days_ago}


def test_history_retention_disable_and_clear(tmp_path):
    store = HistoryStore(str(tmp_path / "h.jsonl"), retention_days=30)
    for days in (100, 1):
        store.append(row(days))
    assert store.purge_expired() == 1 and [r["d"] for r in store.read()] == [1]
    assert store.purge_expired() == 0
    store.retention_days = 0
    assert store.purge_expired() == 0
    store.enabled = False
    store.append(row(0))
    assert len(store.read()) == 1
    store.clear()
    store.clear()
    assert store.read() == []


def test_history_write_failure_is_not_fatal(tmp_path):
    HistoryStore(str(tmp_path / "no" / "dir" / "h")).append({})


def test_cache_ttl_size_and_invalidation(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    cache = TTLCache(ttl=10, max_entries=2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1
    cache.put("c", 3)  # "b" is the least recently used
    assert cache.get("b") is None and len(cache) == 2
    cache.invalidate("a")
    assert cache.get("a") is None
    now[0] = 11
    assert cache.get("c") is None
    cache.put("d", 4)
    cache.clear()
    assert len(cache) == 0


def test_metrics(tmp_path):
    path = str(tmp_path / "m.json")
    metrics = Metrics(path)
    assert "No requests" in metrics.report()
    metrics.add("p/m", "ok")
    metrics.add("p/m", "seconds", 2.0)
    metrics.add("p/m", "retry")
    metrics.add("p/m", "cache_hit")
    metrics.save()
    again = Metrics(path)
    assert again.data["p/m"]["seconds"] == 2.0
    rep = again.report({"p/m": 0.5})
    assert "0.5000" in rep and "cache hit rate 50%" in rep
    saved = json.loads(open(path).read())
    assert saved["schema_version"] == 2 and set(saved["models"]["p/m"]) == {"ok", "seconds", "retry", "cache_hit"}
    again.clear()
    again.clear()
    assert Metrics(path).data == {}
    Metrics(str(tmp_path / "no" / "dir")).save()


def test_perceptual_hash_cache_matches_over_98_percent_without_ttl():
    import io

    from PIL import Image, ImageDraw

    from autoquiz.storage.cache import PerceptualCache, compute_phash, phash_similarity

    base = Image.open("benchmarks/images/fc_001_loop_sum.png").convert("RGB")
    other = Image.open("benchmarks/images/fc_002_branching.png").convert("RGB")
    buf = io.BytesIO()
    base.save(buf, format="JPEG", quality=78)
    recompressed = Image.open(buf).convert("RGB")
    with_cursor = base.copy()
    ImageDraw.Draw(with_cursor).line((700, 150, 700, 175), fill=(0, 0, 0), width=2)

    h_base = compute_phash(base)
    assert phash_similarity(h_base, compute_phash(recompressed)) > 0.98
    assert phash_similarity(h_base, compute_phash(with_cursor)) > 0.98
    assert phash_similarity(h_base, compute_phash(other)) < 0.98

    from autoquiz.storage.cache import semantic_fingerprint, thumbnail

    def proof(img, text="Which value is printed at the end? A. 10 B. 20"):
        return semantic_fingerprint(text), thumbnail(img)

    scope = ("Auto", "v1", ("gemini",))
    pcache = PerceptualCache(similarity_threshold=0.98, max_entries=2)
    eid = pcache.put(scope, h_base, {"answer": "C"}, proof(base))
    assert pcache.get(("Auto", "v1", ("groq",)), compute_phash(recompressed), lambda: proof(recompressed)) is None
    assert pcache.get(scope, compute_phash(other), lambda: proof(other)) is None
    hit = pcache.get(scope, compute_phash(with_cursor), lambda: proof(with_cursor))
    assert hit is not None and hit[0] == eid and hit[1] == {"answer": "C"} and hit[2] > 0.98

    pcache.put(scope, compute_phash(other), {"answer": "A"}, proof(other, "Which branch is taken here? A. yes B. no"))
    pcache.put(scope, h_base ^ 0xFF, {"answer": "D"}, proof(base, "A third, different question text? A. 1 B. 2"))
    assert len(pcache) == 2
    pcache.invalidate(eid)
    pcache.clear()
    assert len(pcache) == 0


def test_region_monitor_selection_and_presets_format():
    from autoquiz.capture.screen import monitor_index_at, normalize_region_rect, pick_monitor, split_region

    mons = [
        {"left": 0, "top": 0, "width": 4480, "height": 1440},  # virtual desktop
        {"left": 0, "top": 0, "width": 1920, "height": 1080},
        {"left": 1920, "top": 0, "width": 2560, "height": 1440},
    ]
    box, idx = split_region({"box": [0.5, 0.5, 1.0, 1.0], "monitor": 2})
    assert idx == 2
    # same fractions land on the right pixels whatever the monitor's resolution/DPI
    assert normalize_region_rect(box, pick_monitor(mons, idx)) == {"left": 3200, "top": 720, "width": 1280, "height": 720}
    assert normalize_region_rect(box, pick_monitor(mons, 1)) == {"left": 960, "top": 540, "width": 960, "height": 540}
    assert split_region([0.1, 0.1, 0.5, 0.5]) == ([0.1, 0.1, 0.5, 0.5], 1)  # legacy configs keep working
    assert pick_monitor(mons, 5) is mons[1] and pick_monitor(mons, 0) is mons[1]  # unplugged monitor -> primary
    assert monitor_index_at(mons, 2000, 10) == 2 and monitor_index_at(mons, 10, 10) == 1
    assert monitor_index_at(mons, 9999, 9999) == 1


def test_grab_uses_monitor_of_saved_region(monkeypatch):
    from autoquiz.capture import screen

    mons = [
        {"left": 0, "top": 0, "width": 3000, "height": 1000},
        {"left": 0, "top": 0, "width": 1000, "height": 1000},
        {"left": 1000, "top": 0, "width": 2000, "height": 1000},
    ]
    grabbed = []

    class Shot:
        size = (10, 10)
        bgra = bytes(400)

    class Sct:
        monitors = mons

        def grab(self, rect):
            grabbed.append(dict(rect))
            return Shot()

    monkeypatch.setattr(screen, "_get_sct", lambda: (Sct(), None))
    screen.grab({"box": [0.0, 0.0, 0.5, 0.5], "monitor": 2})
    screen.grab_screen(2)
    screen.grab([0.0, 0.0, 0.5, 0.5])
    assert grabbed == [
        {"left": 1000, "top": 0, "width": 1000, "height": 500},
        mons[2],
        {"left": 0, "top": 0, "width": 500, "height": 500},
    ]


def test_ollama_models_falls_back_to_openai_models_endpoint(monkeypatch):
    from autoquiz.providers import ollama_models

    class Reply:
        def __init__(self, data):
            self.data = data

        def json(self):
            return self.data

    def fake_get(url, timeout=1.0):
        if url.endswith("/api/tags"):
            return Reply({"error": "not found"})  # llama-server / vLLM have no /api/tags
        return Reply({"data": [{"id": "qwen2.5-coder-1.5b"}, {"id": "llama-3.2-3b"}]})

    monkeypatch.setattr(ollama_models.requests, "get", fake_get)
    assert ollama_models.ollama_models() == ["qwen2.5-coder-1.5b", "llama-3.2-3b"]
