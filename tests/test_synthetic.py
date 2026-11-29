from sgf_grasp.data.manifest import build_manifest, manifest_summary
from sgf_grasp.data.synthetic import create_synthetic_release


def test_synthetic_release_can_build_manifest(tmp_path) -> None:
    base_root, annotation_root = create_synthetic_release(
        tmp_path,
        scenes=2,
        image_size=64,
    )
    records, diagnostics = build_manifest(
        base_root,
        annotation_root,
        split="synthetic",
    )

    assert diagnostics == []
    assert manifest_summary(records) == {
        "samples": 4,
        "scenes": 2,
        "objects": 4,
        "instructions": 8,
        "grasps": 4,
        "samples_in_multi_instruction_scenes": 4,
        "multi_instruction_sample_fraction": 1.0,
    }
