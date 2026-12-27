import pytest

from aquilesimage.models import ConfigsServe, ImageModel, VideoModels
from aquilesimage.utils.model_identity import (
    parse_served_model_names,
    public_model_names,
    resolve_requested_model,
    validate_model_identity_config,
)


def test_parse_served_model_names_accepts_repeated_and_comma_separated_values():
    assert parse_served_model_names(["alias-1", "alias-2, alias-3", "alias-1"]) == [
        "alias-1",
        "alias-2",
        "alias-3",
    ]


def test_parse_served_model_names_rejects_invalid_values():
    with pytest.raises(ValueError):
        parse_served_model_names(123)
    with pytest.raises(ValueError):
        parse_served_model_names(["ok", 3])


def test_public_model_names_exposes_aliases_only_when_configured():
    assert public_model_names("org/model", None) == ["org/model"]
    assert public_model_names("org/model", []) == ["org/model"]
    assert public_model_names("org/model", ["alias-a", "alias-b"]) == [
        "alias-a",
        "alias-b",
    ]


def test_resolve_requested_model_accepts_alias_canonical_and_omitted():
    loaded = "org/custom-model"
    aliases = ["my-model", "img-prod"]

    assert resolve_requested_model(None, loaded, aliases) == loaded
    assert resolve_requested_model(loaded, loaded, aliases) == loaded
    assert resolve_requested_model("my-model", loaded, aliases) == loaded
    assert resolve_requested_model(" img-prod ", loaded, aliases) == loaded
    assert resolve_requested_model("other-model", loaded, aliases) is None
    assert resolve_requested_model("org/native-other", loaded, aliases) is None


def test_resolve_requested_model_handles_enum_values():
    loaded = ImageModel.FLUX_1_DEV.value
    assert resolve_requested_model(ImageModel.FLUX_1_DEV, loaded, None) == loaded


def test_validate_model_identity_accepts_reference_pipeline_and_aliases():
    aliases, reference = validate_model_identity_config(
        model="org/my-flux",
        served_model_name=["my-flux", "flux-prod"],
        model_reference_pipeline=ImageModel.FLUX_1_DEV,
    )

    assert aliases == ["my-flux", "flux-prod"]
    assert reference == ImageModel.FLUX_1_DEV.value


def test_validate_model_identity_allows_native_model_without_reference():
    aliases, reference = validate_model_identity_config(
        model=ImageModel.FLUX_2,
        model_reference_pipeline=None,
    )

    assert aliases == []
    assert reference is None


def test_validate_model_identity_allows_same_native_reference():
    _, reference = validate_model_identity_config(
        model=ImageModel.FLUX_2,
        model_reference_pipeline=ImageModel.FLUX_2,
    )

    assert reference == ImageModel.FLUX_2.value


@pytest.mark.parametrize(
    "reference",
    [
        "not/a-native-model",
        VideoModels.WAN2_2_API,
        "gguf:flux1-dev-q4k",
        ImageModel.KREA2RETROANIME,
    ],
)
def test_validate_model_identity_rejects_invalid_reference_pipelines(reference):
    with pytest.raises(ValueError):
        validate_model_identity_config(
            model="org/custom",
            model_reference_pipeline=reference,
        )


def test_validate_model_identity_rejects_reference_for_video_loaded_model():
    with pytest.raises(ValueError):
        validate_model_identity_config(
            model=VideoModels.WAN2_2_API,
            model_reference_pipeline=ImageModel.FLUX_1_DEV,
        )


def test_validate_model_identity_rejects_reference_for_gguf_loaded_model():
    with pytest.raises(ValueError):
        validate_model_identity_config(
            model="gguf:flux1-dev-q4k",
            model_reference_pipeline=ImageModel.FLUX_1_DEV,
        )


def test_validate_model_identity_rejects_native_model_with_different_reference():
    with pytest.raises(ValueError):
        validate_model_identity_config(
            model=ImageModel.FLUX_1_DEV,
            model_reference_pipeline=ImageModel.FLUX_2,
        )


def test_validate_model_identity_rejects_auto_pipeline_with_reference():
    with pytest.raises(ValueError):
        validate_model_identity_config(
            model="org/custom",
            model_reference_pipeline=ImageModel.FLUX_1_DEV,
            auto_pipeline=True,
        )


def test_configs_serve_stores_identity_fields():
    conf = ConfigsServe(
        model="org/custom",
        model_reference_pipeline=ImageModel.FLUX_1_DEV.value,
        served_model_name=["my-flux", "flux-prod"],
    )

    assert conf.model_reference_pipeline == ImageModel.FLUX_1_DEV.value
    assert conf.served_model_name == ["my-flux", "flux-prod"]
