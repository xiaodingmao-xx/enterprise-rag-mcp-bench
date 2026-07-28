from src.core.settings import Settings
from tests.unit.test_page_retrieval_settings import _base_settings


def test_video_ingestion_defaults_to_disabled():
    settings = Settings.from_dict(_base_settings())

    assert settings.video_ingestion.enabled is False
    assert settings.video_ingestion.frame_interval_seconds == 10.0
    assert settings.video_ingestion.asr_model == "small"
    assert settings.video_ingestion.device == "cpu"


def test_video_ingestion_settings_are_parsed():
    data = _base_settings()
    data["video_ingestion"] = {
        "enabled": True,
        "frame_interval_seconds": 4,
        "asr_model": "tiny",
        "device": "cuda",
        "compute_type": "float16",
        "max_duration_minutes": 12,
        "output_dir": "./data/db/video_frames",
    }

    settings = Settings.from_dict(data)

    assert settings.video_ingestion.enabled is True
    assert settings.video_ingestion.frame_interval_seconds == 4.0
    assert settings.video_ingestion.asr_model == "tiny"
    assert settings.video_ingestion.device == "cuda"
    assert settings.video_ingestion.max_duration_minutes == 12.0
