import io
import pickle
import zipfile

from sgf_grasp.data.prepare_official import (
    annotation_group,
    extract_selected_annotations,
    load_split_groups,
    scene_ids_from_groups,
)


def test_split_parsing_and_selected_annotation_extraction(tmp_path) -> None:
    split = tmp_path / "split.obj"
    with split.open("wb") as file:
        pickle.dump(["scene_with_underscore_2"], file)
    groups = load_split_groups([split])
    assert groups == {"scene_with_underscore_2"}
    assert scene_ids_from_groups(groups) == {"scene_with_underscore"}
    assert annotation_group("folder/scene_with_underscore_2_1.pkl") in groups

    archive = tmp_path / "annotations.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("annotations/scene_with_underscore_2_0.pkl", b"selected")
        output.writestr("annotations/other_scene_0_0.pkl", b"ignored")
    output_dir = tmp_path / "output"
    assert extract_selected_annotations(archive, groups, output_dir) == 1
    assert (output_dir / "scene_with_underscore_2_0.pkl").read_bytes() == b"selected"


def test_zip_fixture_is_valid() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("image/example.jpg", b"image bytes")
    with zipfile.ZipFile(io.BytesIO(buffer.getvalue())) as archive:
        assert archive.read("image/example.jpg") == b"image bytes"
