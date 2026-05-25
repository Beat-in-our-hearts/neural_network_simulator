from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_script(name: str) -> str:
    return (ROOT / "scripts" / name).read_text(encoding="utf-8")


def test_stage1_128_script_uses_128_paths_and_resolution():
    text = read_script("04_train_p4_stage1_128.sh")

    assert "data/processed/agibot_train_392_128.zarr" in text
    assert "dataset.resolution=128" in text
    assert "outputs/p4_128" in text
    assert "algorithm.training_stage=1" in text
    assert "stage1_50k.ckpt" in text
    assert 'NUM_WORKERS="${NUM_WORKERS:-4}"' in text
    assert "experiment.training.data.num_workers=$NUM_WORKERS" in text
    assert "LATEST_CKPT=" in text


def test_stage2_128_script_uses_stage1_128_checkpoint_and_output():
    text = read_script("05_train_p4_stage2_128.sh")

    assert "data/processed/agibot_train_392_128.zarr" in text
    assert "dataset.resolution=128" in text
    assert "outputs/p4_128_stage2" in text
    assert "algorithm.training_stage=2" in text
    assert "stage1_50k.ckpt" in text
    assert "stage2_50k.ckpt" in text
    assert 'NUM_WORKERS="${NUM_WORKERS:-4}"' in text
    assert "experiment.training.data.num_workers=$NUM_WORKERS" in text
    assert "LATEST_CKPT=" in text


def test_stage3_128_script_uses_stage2_128_checkpoint_and_output():
    text = read_script("06_train_p4_stage3_128.sh")

    assert "data/processed/agibot_train_392_128.zarr" in text
    assert "dataset.resolution=128" in text
    assert "outputs/p4_128_stage3" in text
    assert "algorithm.training_stage=3" in text
    assert "stage2_50k.ckpt" in text
    assert "stage3_20k.ckpt" in text
    assert 'NUM_WORKERS="${NUM_WORKERS:-4}"' in text
    assert "experiment.training.data.num_workers=$NUM_WORKERS" in text
    assert "LATEST_CKPT=" in text
