"""
End-to-end Fit Journey Onboarding Flow test against the Python + Blender 3D worker.
Mirrors the onboarding screens in docs/figma/screens/onboarding without touching Laravel code:
  1. Personal Details (gender, height, weight)
  2. AI Body Scan (front + side synthetic user photo -> /v1/body-scan/analyze)
  3. Style Preferences & Lifestyle (cut, product_color, wear_style)
  4. Virtual Fit Preview (/v1/avatar/generate -> headless Blender .glb)
  5. GLB Binary Validation (glTF 2.0 magic, extensionsRequired=None, downloadable)
"""

import io
import json
import struct
import time
from itertools import combinations
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app

client = TestClient(app)
AUTH_HEADERS = {"X-Internal-Token": settings.internal_token}
REALISTIC_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "realistic_user_front.jpg"


def _make_synthetic_user_photo() -> bytes:
    """Creates a synthetic full-body portrait PNG with distinct hair/skin/top/bottom colors."""
    img = Image.new("RGB", (240, 480), (245, 245, 245))
    draw = ImageDraw.Draw(img)
    # Hair
    draw.rectangle([85, 20, 155, 70], fill=(42, 26, 14))
    # Face/skin
    draw.rectangle([90, 70, 150, 135], fill=(214, 164, 132))
    # Top garment
    draw.rectangle([65, 145, 175, 270], fill=(32, 78, 128))
    # Bottom denim
    draw.rectangle([75, 270, 165, 420], fill=(28, 42, 68))
    # Footwear
    draw.rectangle([75, 420, 165, 465], fill=(30, 30, 30))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _assert_valid_glb(glb_bytes: bytes) -> dict:
    magic, version, total_len = struct.unpack("<4sII", glb_bytes[:12])
    assert magic == b"glTF", f"Invalid GLB magic: {magic!r}"
    assert version == 2, f"Unexpected glTF version: {version}"
    assert total_len == len(glb_bytes)
    chunk_len, chunk_type = struct.unpack("<II", glb_bytes[12:20])
    assert chunk_type == 0x4E4F534A  # 'JSON'
    gltf = json.loads(glb_bytes[20 : 20 + chunk_len].decode("utf-8"))
    assert gltf.get("extensionsRequired") is None, (
        f"extensionsRequired must be None for viewer compatibility, got {gltf.get('extensionsRequired')}"
    )
    return gltf


def _assert_no_wolf3d(gltf: dict, glb_bytes: bytes) -> None:
    assert all("Wolf3D" not in m.get("name", "") for m in gltf.get("meshes", []))
    assert b"Wolf3D" not in glb_bytes


def _assert_hair_brow_lash_alpha(gltf: dict) -> None:
    mask_mats = {m.get("name", ""): m.get("alphaMode") for m in gltf.get("materials", [])}
    assert mask_mats.get("MPFBHair") == "MASK", f"MPFBHair alphaMode={mask_mats.get('MPFBHair')}"
    assert mask_mats.get("MPFBEyelashes") in ("BLEND", "MASK"), (
        f"MPFBEyelashes alphaMode={mask_mats.get('MPFBEyelashes')}"
    )
    if "MPFBEyebrows" in mask_mats:
        assert mask_mats["MPFBEyebrows"] in ("BLEND", "MASK"), (
            f"MPFBEyebrows alphaMode={mask_mats['MPFBEyebrows']}"
        )


def _assert_mpfb2_size(gen_data: dict) -> None:
    assert gen_data["status"] == "ok"
    assert gen_data["mode"] == "mpfb2_360"
    assert gen_data["size_bytes"] > 100_000
    assert gen_data["size_bytes"] < 8_000_000


def _bin_blob(glb_bytes: bytes) -> bytes:
    json_len = struct.unpack_from("<I", glb_bytes, 12)[0]
    bin_at = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<II", glb_bytes, bin_at)
    assert bin_type == 0x004E4942, f"Expected BIN chunk, got {bin_type:#x}"
    start = bin_at + 8
    return glb_bytes[start : start + bin_len]


def _position_bounds(glb_bytes: bytes):
    """Per-mesh POSITION (min, max, count). Decodes vertices when the accessor omits bounds."""
    gltf = _assert_valid_glb(glb_bytes)
    blob = _bin_blob(glb_bytes)
    bounds = []
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            idx = prim.get("attributes", {}).get("POSITION")
            if idx is None:
                continue
            acc = gltf["accessors"][idx]
            count = int(acc["count"])
            if acc.get("min") and acc.get("max"):
                bounds.append((tuple(acc["min"]), tuple(acc["max"]), count))
                continue
            view = gltf["bufferViews"][acc["bufferView"]]
            start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
            stride = view.get("byteStride") or 12
            xs, ys, zs = [], [], []
            for i in range(count):
                x, y, z = struct.unpack_from("<3f", blob, start + i * stride)
                xs.append(x)
                ys.append(y)
                zs.append(z)
            bounds.append(
                ((min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs)), count)
            )
    assert bounds, "GLB has no POSITION accessors"
    return tuple(bounds)


def _generate(data: dict, photo: tuple | None = None) -> tuple[dict, bytes]:
    kwargs = {"headers": AUTH_HEADERS, "data": data}
    if photo is not None:
        kwargs["files"] = {"photo": photo}
    res = client.post("/v1/avatar/generate", **kwargs)
    assert res.status_code == 200, res.text
    body = res.json()
    _assert_mpfb2_size(body)
    dl = client.get(body["download_url"], headers=AUTH_HEADERS)
    assert dl.status_code == 200
    return body, dl.content


def test_health_and_auth():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "Blender" in body["blender"]

    unauth = client.post("/v1/body-scan/analyze", data={"gender": "female"})
    assert unauth.status_code == 401


def test_full_onboarding_fit_journey_female():
    photo_bytes = _make_synthetic_user_photo()

    # Step 1 & 2: Personal Details + AI Body Scan
    scan_res = client.post(
        "/v1/body-scan/analyze",
        headers=AUTH_HEADERS,
        data={"gender": "female", "height_cm": "168", "weight_kg": "62"},
        files={
            "front_photo": ("front.png", photo_bytes, "image/png"),
            "side_photo": ("side.png", photo_bytes, "image/png"),
        },
    )
    assert scan_res.status_code == 200, scan_res.text
    scan_data = scan_res.json()
    assert scan_data["status"] == "ok"
    est = scan_data["estimated_measurements"]
    assert est["height_cm"] == 168.0
    assert 50.0 < est["waist_cm"] < 120.0

    # Step 3 & 4: Style Preferences + Virtual Fit Preview (Blender GLB generation)
    gen_res = client.post(
        "/v1/avatar/generate",
        headers=AUTH_HEADERS,
        data={
            "gender": "female",
            "cut": "straight",
            "height_cm": str(est["height_cm"]),
            "waist_cm": str(est["waist_cm"]),
            "hip_cm": str(est["hip_cm"]),
            "chest_cm": str(est["chest_cm"]),
            "thigh_cm": str(est["thigh_cm"]),
            "inseam_cm": str(est["inseam_cm"]),
            "skin_tone_hex": scan_data["skin_tone_hex"],
            "product_color": "#1e3a5f",
            "wear_style": "casual",
        },
        files={"photo": ("front.png", photo_bytes, "image/png")},
    )
    assert gen_res.status_code == 200, gen_res.text
    gen_data = gen_res.json()
    _assert_mpfb2_size(gen_data)

    # Step 5: Download & validate GLB binary (MPFB2 user avatar, NOT Wolf3D mannequin)
    dl_res = client.get(gen_data["download_url"], headers=AUTH_HEADERS)
    assert dl_res.status_code == 200
    gltf = _assert_valid_glb(dl_res.content)
    assert len(gltf.get("meshes", [])) >= 1
    assert len(gltf.get("materials", [])) >= 1
    _assert_no_wolf3d(gltf, dl_res.content)


def test_full_onboarding_fit_journey_male():
    photo_bytes = _make_synthetic_user_photo()

    scan_res = client.post(
        "/v1/body-scan/analyze",
        headers=AUTH_HEADERS,
        data={"gender": "male", "height_cm": "180", "weight_kg": "78"},
        files={"front_photo": ("front.png", photo_bytes, "image/png")},
    )
    assert scan_res.status_code == 200
    est = scan_res.json()["estimated_measurements"]

    gen_res = client.post(
        "/v1/avatar/generate",
        headers=AUTH_HEADERS,
        data={
            "gender": "male",
            "cut": "slim",
            "height_cm": str(est["height_cm"]),
            "waist_cm": str(est["waist_cm"]),
            "hip_cm": str(est["hip_cm"]),
            "chest_cm": str(est["chest_cm"]),
            "product_color": "#263248",
        },
        files={"photo": ("front.png", photo_bytes, "image/png")},
    )
    assert gen_res.status_code == 200, gen_res.text
    gen_data = gen_res.json()
    _assert_mpfb2_size(gen_data)
    dl_res = client.get(gen_data["download_url"], headers=AUTH_HEADERS)
    assert dl_res.status_code == 200
    gltf = _assert_valid_glb(dl_res.content)
    _assert_no_wolf3d(gltf, dl_res.content)


def test_realistic_user_image_onboarding():
    assert REALISTIC_FIXTURE.exists(), f"Missing fixture: {REALISTIC_FIXTURE}"
    photo_bytes = REALISTIC_FIXTURE.read_bytes()

    # Step 1 & 2: Personal Details + AI Body Scan with realistic user photo
    scan_res = client.post(
        "/v1/body-scan/analyze",
        headers=AUTH_HEADERS,
        data={"gender": "female", "height_cm": "166", "weight_kg": "59"},
        files={"front_photo": ("realistic_user_front.jpg", photo_bytes, "image/jpeg")},
    )
    assert scan_res.status_code == 200, scan_res.text
    scan_data = scan_res.json()
    est = scan_data["estimated_measurements"]
    print("\nREALISTIC_SCAN_DATA:", json.dumps(scan_data))

    # Step 3 & 4: skinny, straight, bootcut, and relaxed must export different GLBs
    photo = ("realistic_user_front.jpg", photo_bytes, "image/jpeg")
    base = {
        "gender": "female",
        "height_cm": str(est["height_cm"]),
        "waist_cm": str(est["waist_cm"]),
        "hip_cm": str(est["hip_cm"]),
        "chest_cm": str(est["chest_cm"]),
        "thigh_cm": str(est["thigh_cm"]),
        "inseam_cm": str(est["inseam_cm"]),
        "skin_tone_hex": scan_data["skin_tone_hex"],
        "rise": "mid_rise",
        "length": "full_length",
        "wear_style": "casual",
    }
    glbs = {}
    for cut in ("skinny", "straight", "bootcut", "relaxed"):
        gen_data, content = _generate({**base, "cut": cut}, photo=photo)
        gltf = _assert_valid_glb(content)
        assert len(gltf.get("meshes", [])) >= 1
        assert len(gltf.get("materials", [])) >= 1
        _assert_no_wolf3d(gltf, content)
        glbs[cut] = content
        print(f"REALISTIC_AVATAR_GEN_{cut}:", json.dumps(gen_data))

    for left, right in combinations(glbs, 2):
        assert glbs[left] != glbs[right], f"{left} and {right} exported the same GLB"


def test_slim_versus_larger_measurements_change_mesh():
    assert REALISTIC_FIXTURE.exists(), f"Missing fixture: {REALISTIC_FIXTURE}"
    photo = ("realistic_user_front.jpg", REALISTIC_FIXTURE.read_bytes(), "image/jpeg")
    shared = {
        "gender": "female",
        "cut": "straight",
        "wear_style": "casual",
        "rise": "mid_rise",
        "length": "full_length",
    }
    slim = {
        **shared,
        "height_cm": "165",
        "waist_cm": "60",
        "hip_cm": "84",
        "chest_cm": "78",
        "thigh_cm": "46",
        "inseam_cm": "74",
    }
    larger = {
        **shared,
        "height_cm": "185",
        "waist_cm": "118",
        "hip_cm": "140",
        "chest_cm": "128",
        "thigh_cm": "80",
        "inseam_cm": "86",
    }
    _, slim_glb = _generate(slim, photo=photo)
    _, larger_glb = _generate(larger, photo=photo)
    _assert_valid_glb(slim_glb)
    _assert_valid_glb(larger_glb)
    assert _position_bounds(slim_glb) != _position_bounds(larger_glb)


def test_measurements_only_generate():
    gen_data, content = _generate(
        {
            "gender": "female",
            "cut": "straight",
            "height_cm": "168",
            "waist_cm": "70",
            "hip_cm": "96",
            "chest_cm": "88",
            "thigh_cm": "54",
            "inseam_cm": "76",
            "skin_tone_hex": "#c68642",
            "product_color": "#1e3a5f",
            "wear_style": "casual",
        }
    )
    assert gen_data["mode"] == "mpfb2_360"
    assert gen_data["colors_applied"]["skin"] == "#c68642"
    assert gen_data["colors_applied"]["bottom"] == "#1e3a5f"
    gltf = _assert_valid_glb(content)
    assert len(gltf.get("meshes", [])) >= 1
    _assert_no_wolf3d(gltf, content)


def test_product_fit_and_stretch_change_metrics_and_mesh():
    base_body = {
        "gender": "female",
        "cut": "slim",
        "height_cm": "168",
        "waist_cm": "76",
        "hip_cm": "98",
        "chest_cm": "90",
        "thigh_cm": "56",
        "inseam_cm": "76",
        "rise": "mid_rise",
        "length": "full_length",
    }
    snug_stretch, snug_glb = _generate(
        {
            **base_body,
            "product_waist_cm": "73",
            "product_hip_cm": "95",
            "product_inseam_cm": "72",
            "fabric_stretch_percentage": "6",
            "size_label": "28",
        }
    )
    roomy_rigid, roomy_glb = _generate(
        {
            **base_body,
            "product_waist_cm": "84",
            "product_hip_cm": "106",
            "product_inseam_cm": "81",
            "fabric_stretch_percentage": "0",
            "size_label": "32",
        }
    )

    m_snug = snug_stretch["fit_metrics"]
    m_roomy = roomy_rigid["fit_metrics"]
    assert m_snug is not None and m_roomy is not None
    assert m_snug["waist_ease_cm"] == -3.0
    assert m_roomy["waist_ease_cm"] == 8.0
    assert m_snug["inseam_diff_cm"] == -4.0
    assert m_roomy["inseam_diff_cm"] == 5.0
    assert m_snug["strain_pct"] > m_roomy["strain_pct"]
    assert m_snug["drape_description"] != m_roomy["drape_description"]
    assert _position_bounds(snug_glb) != _position_bounds(roomy_glb)


def _extract_material_textures(glb_bytes: bytes) -> dict[str, dict]:
    """Extract material metadata and decoded baseColorTexture PIL images from a GLB."""
    gltf = _assert_valid_glb(glb_bytes)
    blob = _bin_blob(glb_bytes)
    out: dict[str, dict] = {}
    textures = gltf.get("textures", [])
    images = gltf.get("images", [])
    views = gltf.get("bufferViews", [])
    for mat in gltf.get("materials", []):
        name = mat.get("name", "")
        pbr = mat.get("pbrMetallicRoughness", {})
        bc = pbr.get("baseColorTexture")
        norm = mat.get("normalTexture")
        bc_img = None
        if isinstance(bc, dict) and bc.get("index") is not None:
            src_idx = textures[bc["index"]]["source"]
            img_def = images[src_idx]
            bv = views[img_def["bufferView"]]
            start = bv.get("byteOffset", 0)
            raw = blob[start : start + bv["byteLength"]]
            bc_img = Image.open(io.BytesIO(raw)).convert("RGB")
        out[name] = {"has_base": bc is not None, "has_normal": norm is not None, "base_image": bc_img}
    return out


def _mesh_y_min(glb_bytes: bytes, mesh_name: str) -> float:
    """Minimum vertical (glTF +Y) coordinate of a named mesh."""
    gltf = _assert_valid_glb(glb_bytes)
    blob = _bin_blob(glb_bytes)
    for mesh in gltf.get("meshes", []):
        if mesh.get("name") != mesh_name:
            continue
        ys = []
        for prim in mesh.get("primitives", []):
            idx = prim.get("attributes", {}).get("POSITION")
            if idx is None:
                continue
            acc = gltf["accessors"][idx]
            if acc.get("min"):
                ys.append(float(acc["min"][1]))
                continue
            view = gltf["bufferViews"][acc["bufferView"]]
            start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
            stride = view.get("byteStride") or 12
            for i in range(int(acc["count"])):
                ys.append(struct.unpack_from("<3f", blob, start + i * stride)[1])
        assert ys, f"No POSITION vertices for {mesh_name}"
        return min(ys)
    raise AssertionError(f"Mesh {mesh_name!r} not found in GLB")


def _make_patterned_user_photo() -> bytes:
    """Synthetic portrait with a bright red chest square on a navy top and striped/washed jeans."""
    img = Image.new("RGB", (360, 720), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle([130, 30, 230, 105], fill=(42, 26, 14))  # Hair
    draw.rectangle([135, 105, 225, 200], fill=(214, 164, 132))  # Face
    # Navy top with bright red front chest graphic
    draw.rectangle([95, 215, 265, 405], fill=(24, 52, 96))
    draw.rectangle([155, 265, 205, 325], fill=(235, 40, 40))
    # Denim bottom with distinct vertical wash stripes
    draw.rectangle([110, 405, 250, 630], fill=(35, 65, 115))
    for x in range(125, 245, 20):
        draw.rectangle([x, 420, x + 7, 615], fill=(165, 195, 235))
    draw.rectangle([110, 630, 250, 695], fill=(30, 30, 30))  # Shoes
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_garment_photo() -> bytes:
    """Standalone flat-lay jeans image with distinct gold/light-wash pattern."""
    img = Image.new("RGB", (320, 480), (248, 248, 248))
    draw = ImageDraw.Draw(img)
    draw.rectangle([60, 40, 260, 440], fill=(48, 88, 148))
    draw.rectangle([90, 110, 140, 320], fill=(195, 215, 240))
    draw.rectangle([180, 110, 230, 320], fill=(195, 215, 240))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_garment_texture_projection_pbr_lights_and_back_isolation():
    import numpy as np

    photo_bytes = _make_patterned_user_photo()
    garment_bytes = _make_garment_photo()

    # 1) Patterned user photo -> MPFBTop & MPFBBottom embed patterned textures + normals + lights
    gen_data, glb = _generate(
        {
            "gender": "female",
            "cut": "straight",
            "height_cm": "168",
            "waist_cm": "72",
            "hip_cm": "96",
            "chest_cm": "88",
            "wear_style": "sneakers",
        },
        photo=("patterned.png", photo_bytes, "image/png"),
    )
    gltf = _assert_valid_glb(glb)
    lights = (gltf.get("extensions") or {}).get("KHR_lights_punctual", {}).get("lights", [])
    assert len(lights) >= 3, f"Expected 3-point studio lights, got {lights}"

    mats = _extract_material_textures(glb)
    for mname in ("MPFBTop", "MPFBBottom", "MPFBFootwear"):
        assert mname in mats, f"Missing material {mname}"
        assert mats[mname]["has_base"], f"{mname} missing baseColorTexture"
        assert mats[mname]["has_normal"], f"{mname} missing normalTexture"

    top_arr = np.asarray(mats["MPFBTop"]["base_image"], dtype=np.float32)
    bot_arr = np.asarray(mats["MPFBBottom"]["base_image"], dtype=np.float32)
    assert float(top_arr.std()) > 15.0, "MPFBTop texture appears collapsed/uniform"
    assert float(bot_arr.std()) > 15.0, "MPFBBottom texture appears collapsed/uniform"

    # Front chest red square must appear in Front UV island (left half) and NOT on Back (right half)
    w = top_arr.shape[1]
    front_half = top_arr[:, : w // 2]
    back_half = top_arr[:, w // 2 :]
    front_red = (front_half[:, :, 0] > 170) & (front_half[:, :, 1] < 90)
    back_red = (back_half[:, :, 0] > 170) & (back_half[:, :, 1] < 90)
    assert int(front_red.sum()) > 500, "Front chest graphic did not project onto Front UV island"
    assert int(back_red.sum()) == 0, "Front chest graphic leaked onto Back UV island"

    # 2) Dedicated garment_photo upload overrides MPFBBottom texture
    res_g = client.post(
        "/v1/avatar/generate",
        headers=AUTH_HEADERS,
        data={
            "gender": "female",
            "cut": "straight",
            "height_cm": "168",
            "waist_cm": "72",
            "hip_cm": "96",
            "chest_cm": "88",
            "product_color": "#111111",
        },
        files={"garment_photo": ("jeans.png", garment_bytes, "image/png")},
    )
    assert res_g.status_code == 200, res_g.text
    g_body = res_g.json()
    _assert_mpfb2_size(g_body)
    g_glb = client.get(g_body["download_url"], headers=AUTH_HEADERS).content
    g_mats = _extract_material_textures(g_glb)
    g_bot_arr = np.asarray(g_mats["MPFBBottom"]["base_image"], dtype=np.float32)
    assert float(g_bot_arr.std()) > 15.0, "garment_photo did not project onto MPFBBottom"


def test_wear_style_preferred_look_and_extra_long_length():
    import numpy as np

    base = {
        "gender": "female",
        "cut": "straight",
        "height_cm": "168",
        "waist_cm": "74",
        "hip_cm": "96",
        "chest_cm": "90",
        "thigh_cm": "55",
        "inseam_cm": "76",
    }
    _, boots_glb = _generate({**base, "wear_style": "with_boots", "preferred_look": "vintage"})
    _, heels_glb = _generate({**base, "wear_style": "heels", "preferred_look": "clean"})
    _, extra_long_glb = _generate({**base, "length": "extra_long"})
    _, full_glb = _generate({**base, "length": "full_length"})

    assert _position_bounds(boots_glb) != _position_bounds(heels_glb)
    boots_mats = _extract_material_textures(boots_glb)
    heels_mats = _extract_material_textures(heels_glb)
    assert boots_mats["MPFBFootwear"]["has_normal"]
    assert boots_mats["MPFBFootwear"]["base_image"].tobytes() != heels_mats["MPFBFootwear"]["base_image"].tobytes()

    # preferred_look="vintage" adds thigh fade/whiskers contrast on the front panel vs "clean"
    v_bot = np.asarray(boots_mats["MPFBBottom"]["base_image"], dtype=np.float32)
    c_bot = np.asarray(heels_mats["MPFBBottom"]["base_image"], dtype=np.float32)
    assert float(v_bot[:, :512].std()) > float(c_bot[:, :512].std()) + 1.5

    # extra_long hem vertical bound (glTF +Y) must be lower than full_length
    assert _mesh_y_min(extra_long_glb, "MPFBBottom") < _mesh_y_min(full_glb, "MPFBBottom")

    # Hair must export MASK; eyelashes BLEND/MASK; optional eyebrows BLEND/MASK when present
    full_gltf = _assert_valid_glb(full_glb)
    _assert_hair_brow_lash_alpha(full_gltf)


def test_multiselect_wear_style_length_and_wash_type():
    import numpy as np

    base = {
        "gender": "female",
        "cut": "straight",
        "height_cm": "168",
        "waist_cm": "74",
        "hip_cm": "96",
        "chest_cm": "90",
        "thigh_cm": "55",
        "inseam_cm": "76",
    }
    _, multi_boots_glb = _generate(
        {
            **base,
            "wear_style": "folded_hem,with_boots",
            "length": "extra_long,full_length",
            "wash_type": "vintage_wash",
        }
    )
    _, raw_sneakers_glb = _generate(
        {
            **base,
            "wear_style": "sneakers",
            "length": "full_length",
            "wash_type": "raw_denim",
        }
    )
    mb_mats = _extract_material_textures(multi_boots_glb)
    rs_mats = _extract_material_textures(raw_sneakers_glb)
    assert mb_mats["MPFBFootwear"]["base_image"].tobytes() != rs_mats["MPFBFootwear"]["base_image"].tobytes()
    assert _mesh_y_min(multi_boots_glb, "MPFBBottom") < _mesh_y_min(raw_sneakers_glb, "MPFBBottom")
    v_arr = np.asarray(mb_mats["MPFBBottom"]["base_image"], dtype=np.float32)
    r_arr = np.asarray(rs_mats["MPFBBottom"]["base_image"], dtype=np.float32)
    assert float(v_arr[:, :512].std()) > float(r_arr[:, :512].std()) + 1.5
    # folded_hem adds lighter cuffed hem band at bottom rows (last 62 rows in glTF UV space / top rows in PIL)
    assert float(v_arr[-55:-20].mean()) > float(r_arr[-55:-20].mean()) + 5.0


def test_skin_pbr_2k_orm_normal_and_size_budget():
    photo = REALISTIC_FIXTURE.read_bytes() if REALISTIC_FIXTURE.is_file() else _make_patterned_user_photo()
    gen_data, glb = _generate(
        {
            "gender": "female",
            "cut": "straight",
            "height_cm": "168",
            "waist_cm": "72",
            "hip_cm": "96",
            "chest_cm": "88",
            "body_shape": "hourglass",
            "age": "28",
        },
        photo=("user.jpg", photo, "image/jpeg"),
    )
    _assert_mpfb2_size(gen_data)
    gltf = _assert_valid_glb(glb)
    mats_by_name = {m.get("name", ""): m for m in gltf.get("materials", [])}
    skin_mat = next((m for n, m in mats_by_name.items() if "skin" in n.lower()), None)
    assert skin_mat is not None, f"Missing skin material in {list(mats_by_name)}"
    pbr = skin_mat.get("pbrMetallicRoughness", {})
    assert pbr.get("metallicRoughnessTexture") is not None, "Skin missing packed ORM roughness texture"
    assert skin_mat.get("occlusionTexture") is not None, "Skin missing packed ORM occlusion texture"
    assert skin_mat.get("normalTexture") is not None, "Skin missing tangent-space normalTexture"

    mats = _extract_material_textures(glb)
    skin_tex_key = skin_mat["name"]
    assert mats[skin_tex_key]["base_image"] is not None
    assert max(mats[skin_tex_key]["base_image"].size) >= 1536, (
        f"Expected 2K skin albedo, got {mats[skin_tex_key]['base_image'].size}"
    )


def test_age_and_mpfb_face_targets_affect_geometry():
    base = {
        "gender": "male",
        "cut": "straight",
        "height_cm": "178",
        "waist_cm": "82",
        "hip_cm": "98",
        "chest_cm": "100",
    }
    # Synthetic male portrait with facial beard/stubble region and neutral side photo
    img = Image.new("RGB", (320, 640), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle([115, 25, 205, 85], fill=(28, 22, 18))
    draw.rectangle([120, 85, 200, 170], fill=(205, 155, 122))
    draw.rectangle([130, 138, 190, 168], fill=(42, 34, 28))  # dark jaw beard patch
    draw.rectangle([85, 180, 235, 345], fill=(40, 48, 60))
    draw.rectangle([100, 345, 220, 560], fill=(32, 46, 72))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    male_photo = buf.getvalue()

    _, young_glb = _generate({**base, "age": "22", "body_shape": "athletic"}, photo=("male.png", male_photo, "image/png"))
    res_old = client.post(
        "/v1/avatar/generate",
        headers=AUTH_HEADERS,
        data={**base, "age": "58", "body_shape": "apple"},
        files=[
            ("photo", ("male.png", male_photo, "image/png")),
            ("side_photo", ("side.png", male_photo, "image/png")),
        ],
    )
    assert res_old.status_code == 200, res_old.text
    old_data = res_old.json()
    _assert_mpfb2_size(old_data)
    old_glb = client.get(old_data["download_url"], headers=AUTH_HEADERS).content
    _assert_valid_glb(old_glb)
    assert _position_bounds(young_glb) != _position_bounds(old_glb)


def test_garment_collar_drape_and_no_alpha_regression():
    photo = _make_patterned_user_photo()
    _, glb = _generate(
        {
            "gender": "female",
            "cut": "straight",
            "height_cm": "166",
            "waist_cm": "72",
            "hip_cm": "95",
            "chest_cm": "88",
            "wear_style": "casual",
        },
        photo=("patterned.png", photo, "image/png"),
    )
    gltf = _assert_valid_glb(glb)
    lights = (gltf.get("extensions") or {}).get("KHR_lights_punctual", {}).get("lights", [])
    assert len(lights) >= 3
    mask_mats = {m["name"]: m.get("alphaMode") for m in gltf.get("materials", [])}
    _assert_hair_brow_lash_alpha(gltf)
    assert mask_mats.get("MPFBEyes") != "BLEND", "MPFBEyes should export opaque without corneal blend sorting bugs"
    mats_by_name = {m.get("name", ""): m for m in gltf.get("materials", [])}
    for gname in ("MPFBTop", "MPFBBottom"):
        gm = mats_by_name[gname]
        assert gm.get("pbrMetallicRoughness", {}).get("metallicRoughnessTexture") is not None
        assert gm.get("occlusionTexture") is not None
        assert gm.get("normalTexture") is not None


def test_cpu_runtime_within_timeout():
    import time

    photo = REALISTIC_FIXTURE.read_bytes() if REALISTIC_FIXTURE.is_file() else _make_synthetic_user_photo()
    t0 = time.perf_counter()
    scan_res = client.post(
        "/v1/body-scan/analyze",
        headers=AUTH_HEADERS,
        data={"gender": "female", "height_cm": "168"},
        files={"front_photo": ("front.jpg", photo, "image/jpeg")},
    )
    assert scan_res.status_code == 200, scan_res.text
    gen_data, glb = _generate(
        {
            "gender": "female",
            "cut": "straight",
            "height_cm": "168",
            "waist_cm": "72",
            "hip_cm": "96",
            "chest_cm": "88",
            "age": "29",
        },
        photo=("front.jpg", photo, "image/jpeg"),
    )
    elapsed = time.perf_counter() - t0
    _assert_mpfb2_size(gen_data)
    _assert_valid_glb(glb)
    assert elapsed < 85.0, f"CPU onboarding analyze+generate exceeded timeout budget: {elapsed:.2f}s"


def test_phase4_bisenet_and_3ddfa_fallback_and_parsing(monkeypatch):
    import cv2
    import numpy as np
    from app.config import settings
    from app.face_parser import parse_face_crop, predict_3ddfa_pose_and_shape
    from app.vision_analyzer import analyze_user_photo

    photo = REALISTIC_FIXTURE.read_bytes() if REALISTIC_FIXTURE.is_file() else _make_patterned_user_photo()
    # 1) Feature flags disabled -> graceful None fallback
    monkeypatch.setattr(settings, "enable_face_parsing", False)
    monkeypatch.setattr(settings, "enable_3ddfa", False)
    assert parse_face_crop(np.zeros((64, 64, 3), np.uint8)) is None
    assert predict_3ddfa_pose_and_shape(np.zeros((128, 128, 3), np.uint8), (10, 10, 50, 50)) is None

    # 2) Feature flags enabled -> BiSeNet & 3DDFA run cleanly on CPU
    monkeypatch.setattr(settings, "enable_face_parsing", True)
    monkeypatch.setattr(settings, "enable_3ddfa", True)
    if REALISTIC_FIXTURE.is_file():
        res = analyze_user_photo(photo, None, "female", {"height_cm": 168.0})
        fp = res.get("face_parsing")
        assert isinstance(fp, dict) and fp.get("parsed_skin_hex"), f"Expected parsed_skin_hex, got {fp}"
        assert fp.get("has_glasses") is False
        assert res.get("face_parse_mask_png") is not None
        pose = (res.get("face_profile") or {}).get("head_pose")
        assert isinstance(pose, dict)
        assert abs(float(pose["yaw_deg"])) < 20.0
        assert abs(float(pose["pitch_deg"])) < 20.0
        assert abs(float(pose["roll_deg"])) < 20.0

        # Verify BiSeNet detects/inpaints eyeglasses frames and 3DDFA detects tilted face roll
        import app.vision_analyzer as va

        ori_bgr = cv2.imread(str(REALISTIC_FIXTURE))
        small_bgr, scale_f = va._downscale(ori_bgr)
        segs = va._segment(small_bgr)
        sy0, sy1 = va._person_span(segs)
        fbox = va._face_box(small_bgr, segs, sy0, sy1)
        fbounds = va._face_crop_bounds(ori_bgr.shape, fbox, scale_f)
        fnamed, _ = va._onnx_face_all(small_bgr, fbox)
        if fbounds is not None and fnamed is not None:
            bx0, byc0, bx1, byc1 = fbounds
            gl_crop = cv2.resize(ori_bgr[byc0:byc1, bx0:bx1], (512, 512))
            inv_s = 1.0 / scale_f
            for ek in ("eye_l", "eye_r"):
                ex = int(((float(fnamed[ek][0]) * inv_s - bx0) / max(1, bx1 - bx0)) * 512)
                ey = int(((float(fnamed[ek][1]) * inv_s - byc0) / max(1, byc1 - byc0)) * 512)
                cv2.ellipse(gl_crop, (ex, ey), (46, 32), 0, 0, 360, (18, 18, 22), 7)
            parsed_gl = parse_face_crop(gl_crop)
            assert parsed_gl is not None and parsed_gl["has_glasses"] is True
            assert not np.array_equal(parsed_gl["clean_bgr"], gl_crop)

            fcx, fcy = fbox[0] + fbox[2] * 0.5, fbox[1] + fbox[3] * 0.5
            rot_m = cv2.getRotationMatrix2D((fcx, fcy), 18.0, 1.0)
            rot_img = cv2.warpAffine(small_bgr, rot_m, (small_bgr.shape[1], small_bgr.shape[0]))
            pose_rot = predict_3ddfa_pose_and_shape(rot_img, fbox)
            assert pose_rot is not None and pose_rot["is_tilted"] is True
            assert abs(float(pose_rot["roll_deg"]) - 18.0) < 8.0

        # Ensure end-to-end Blender generation with face_parse_mask_path & head_pose succeeds
        gen_data, glb = _generate(
            {"gender": "female", "cut": "straight", "height_cm": "168", "age": "28"},
            photo=("user.jpg", photo, "image/jpeg"),
        )
        _assert_mpfb2_size(gen_data)
        _assert_valid_glb(glb)


def test_natural_poses_non_jeans_clothes_and_real_db_robustness():
    """Verify real-world outdoor poses, sunglasses/smiles, bag exclusion, and everyday non-jeans outfits."""
    import cv2
    import numpy as np
    import app.vision_analyzer as va
    from app.face_parser import parse_face_crop

    # 1) Bag (ATR 16) excluded from body widths; dress (ATR 7) / shorts do not force leg skin into jeans texture
    labels_dress = np.zeros((200, 120), dtype=np.uint8)
    labels_dress[20:45, 48:72] = 11  # face
    labels_dress[46:130, 38:82] = 7  # dress
    labels_dress[60:115, 84:102] = 16  # shoulder tote bag
    m_dress = va._masks_from_labels(labels_dress)
    assert int(m_dress["person"][90, 92]) == 0, "Bag pixels must be excluded from body width mask"
    assert int((m_dress["skirt_or_dress"] > 0).sum()) > int((m_dress["pants_only"] > 0).sum())

    # Long pants with outdoor floor noise labeled as `legs` must NOT drop authentic jeans bottom
    labels_pants = np.zeros((200, 120), dtype=np.uint8)
    labels_pants[20:42, 48:72] = 11
    labels_pants[42:96, 40:80] = 4  # top
    labels_pants[96:182, 42:78] = 6  # full-length pants
    labels_pants[140:198, 5:35] = 12  # sidewalk/floor false positive `legs`
    m_pants = va._masks_from_labels(labels_pants)
    p_ys = np.flatnonzero((m_pants["pants_only"] > 0).any(axis=1))
    py0, py1 = va._person_span(m_pants)
    assert (float(p_ys.max()) - py0) / float(max(1, py1 - py0)) > 0.72

    # Shorts ending cleanly above knee (pants_bot_n < 0.72) -> skipped cleanly for jeans texture
    labels_shorts = np.zeros((200, 120), dtype=np.uint8)
    labels_shorts[20:42, 48:72] = 11
    labels_shorts[42:96, 40:80] = 4
    labels_shorts[96:128, 42:78] = 6  # shorts ending mid-thigh
    labels_shorts[128:185, 45:56] = 12  # bare lower leg
    labels_shorts[128:185, 64:75] = 13
    m_shorts = va._masks_from_labels(labels_shorts)
    sh_ys = np.flatnonzero((m_shorts["pants_only"] > 0).any(axis=1))
    sy0, sy1 = va._person_span(m_shorts)
    assert (float(sh_ys.max()) - sy0) / float(max(1, sy1 - sy0)) < 0.72

    # 2) Opaque sunglasses (filled dark lenses covering eyes) -> zeroed in proj_mask instead of TELEA blur cones
    db_dir = Path(r"c:\laragon\www\MultiFitz_Zahra_backend\public\storage\fit_profiles")
    if not db_dir.is_dir():
        return

    # Elena (street pose, opaque sunglasses, tote bag, leather belt): skin must remain light, face box valid
    elena = va.analyze_user_photo(
        (db_dir / "front_6afae1714d6be.jpg").read_bytes(),
        (db_dir / "side_6afae175dd524.jpg").read_bytes(),
        "female",
        {"height_cm": 168.0, "weight_kg": 64.0},
    )
    assert va._hex_luma(elena["colors"]["skin"]) > 110.0, f"Unexpected dark belt skin leak: {elena['colors']['skin']}"
    assert (elena.get("face_parsing") or {}).get("is_sunglasses") is True

    # MeiLin (backlit room, no glasses): no false glasses or chest-Haar eye corruption
    meilin = va.analyze_user_photo(
        (db_dir / "front_6b03f26343fb7.jpg").read_bytes(),
        None,
        "female",
        {"height_cm": 163.0, "weight_kg": 55.0},
    )
    assert (meilin.get("face_parsing") or {}).get("has_glasses") is False
    assert va._hex_luma(meilin["colors"]["eye"]) < 95.0

    # Male curly/wavy hair (`23_QA`): never misclassified into female bun/high_bun
    male_qa = va.analyze_user_photo(
        (db_dir / "front_6afd8d53195e6.jpg").read_bytes(),
        None,
        "male",
        {"height_cm": 178.0, "weight_kg": 74.0},
    )
    assert male_qa["selected_assets"]["hair_id"] not in ("bun", "high_bun")

    # Curvy/plus-size user (`10_Hannah`, 82 kg): t-shirt not mislabeled tank_top; realistic waist estimate
    hannah = va.analyze_user_photo(
        (db_dir / "front_6af6c2d92ad4e.jpg").read_bytes(),
        (db_dir / "side_6af6c2dc72574.jpg").read_bytes(),
        "female",
        {"height_cm": 165.0, "weight_kg": 82.0},
    )
    assert hannah["selected_assets"]["top_id"] != "tank_top"
    assert float(hannah["measurements"]["waist_cm"]) > 80.0

    # Camila (street photo, sunglasses, smiling teeth, tank + tote + bent pose) -> full 3D GLB + mask check
    camila_bytes = (db_dir / "front_6afb15270f908.jpg").read_bytes()
    camila_res = va.analyze_user_photo(camila_bytes, None, "female", {"height_cm": 168.0, "weight_kg": 63.0})
    crop_arr = cv2.imdecode(np.frombuffer(camila_res["face_crop_png"], np.uint8), cv2.IMREAD_COLOR)
    mask_arr = cv2.imdecode(np.frombuffer(camila_res["face_parse_mask_png"], np.uint8), cv2.IMREAD_GRAYSCALE)
    parsed_c = parse_face_crop(crop_arr)
    assert parsed_c is not None and parsed_c.get("is_sunglasses") is True
    # Sunglass lens pixels must remain near 0 in proj_mask
    assert float(mask_arr[parsed_c["glasses_mask"] > 0].mean()) < 45.0

    gen_data, glb = _generate(
        {
            "gender": "female",
            "cut": "skinny",
            "height_cm": "168",
            "waist_cm": "70",
            "hip_cm": "98",
            "chest_cm": "89",
            "wear_style": "sneakers",
            "preferred_look": "perfect_fit",
        },
        photo=("camila.jpg", camila_bytes, "image/jpeg"),
    )
    _assert_mpfb2_size(gen_data)
    _assert_valid_glb(glb)


def _decode_accessor(gltf: dict, blob: bytes, accessor_idx: int):
    import numpy as np

    acc = gltf["accessors"][accessor_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = int(acc["count"])
    comp_map = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    type_n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    dtype = np.dtype(comp_map[acc["componentType"]])
    stride = bv.get("byteStride")
    if stride and stride > dtype.itemsize * type_n:
        raw = np.frombuffer(blob, dtype=np.uint8, count=count * stride, offset=offset).reshape(count, stride)
        arr = np.frombuffer(raw[:, : dtype.itemsize * type_n].tobytes(), dtype=dtype).reshape(count, type_n)
    else:
        arr = np.frombuffer(blob, dtype=dtype, count=count * type_n, offset=offset).reshape(count, type_n)
    return arr.squeeze(-1) if type_n == 1 else arr


def _node_world_matrices(gltf: dict) -> dict[int, "np.ndarray"]:
    import numpy as np

    def _quat_mat(q):
        x, y, z, w = q
        return np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0.0],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0.0],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)

    def _local_mat(node: dict):
        if "matrix" in node:
            return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
        m = np.eye(4, dtype=np.float64)
        s = node.get("scale", [1.0, 1.0, 1.0])
        r = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
        t = node.get("translation", [0.0, 0.0, 0.0])
        m = m @ _quat_mat(r)
        m[:3, :3] *= np.array(s, dtype=np.float64)[None, :]
        m[:3, 3] = np.array(t, dtype=np.float64)
        return m

    nodes = gltf.get("nodes", [])
    parents: dict[int, int] = {}
    for p_idx, n in enumerate(nodes):
        for c_idx in n.get("children", []):
            parents[c_idx] = p_idx

    mesh_mats: dict[int, np.ndarray] = {}

    def _world(idx: int) -> np.ndarray:
        lm = _local_mat(nodes[idx])
        return (_world(parents[idx]) @ lm) if idx in parents else lm

    for idx, n in enumerate(nodes):
        if "mesh" in n:
            mesh_mats[int(n["mesh"])] = _world(idx)
    return mesh_mats


def _assert_no_exposed_body_holes(glb_bytes: bytes) -> dict:
    """Verify finite vertices and zero exposed armpit/torso body-deletion boundary holes."""
    import numpy as np

    gltf = _assert_valid_glb(glb_bytes)
    blob = _bin_blob(glb_bytes)
    mats = gltf.get("materials", [])
    mesh_mats = _node_world_matrices(gltf)
    garment_mat_names = {"MPFBTop", "MPFBOuterwear", "MPFBFullbody", "MPFBBottom", "MPFBFootwear", "MPFBHeadwear"}

    skin_verts_parts = []
    skin_tris_parts = []
    garment_verts_parts = []
    skin_v_offset = 0

    for m_idx, mesh in enumerate(gltf.get("meshes", [])):
        xf = mesh_mats.get(m_idx, np.eye(4, dtype=np.float64))
        for prim in mesh.get("primitives", []):
            pos_idx = prim.get("attributes", {}).get("POSITION")
            if pos_idx is None:
                continue
            pts = _decode_accessor(gltf, blob, pos_idx).astype(np.float64)
            assert np.isfinite(pts).all(), f"Non-finite vertices in mesh {mesh.get('name')}"
            pts_w = (pts @ xf[:3, :3].T) + xf[:3, 3]
            mat_name = mats[prim["material"]].get("name", "") if "material" in prim else ""
            if mat_name == "MPFBSkin" or "skin" in mat_name.lower():
                idx_acc = prim.get("indices")
                if idx_acc is not None:
                    tris = _decode_accessor(gltf, blob, idx_acc).reshape(-1, 3).astype(np.int64)
                    skin_tris_parts.append(tris + skin_v_offset)
                skin_verts_parts.append(pts_w)
                skin_v_offset += len(pts_w)
            elif mat_name in garment_mat_names or any(
                k in (mesh.get("name") or "").lower() for k in ("top", "shirt", "hoodie", "dress", "skirt", "jean", "jogger", "cardigan", "tank", "chino")
            ):
                garment_verts_parts.append(pts_w)

    assert skin_verts_parts, "GLB missing MPFBSkin mesh geometry"
    assert garment_verts_parts, "GLB missing garment mesh geometry"
    skin_v = np.concatenate(skin_verts_parts, axis=0)
    garment_v = np.concatenate(garment_verts_parts, axis=0)

    y_min = float(skin_v[:, 1].min())
    y_max = float(skin_v[:, 1].max())
    height = max(0.5, y_max - y_min)

    exposed_armpit = 0
    exposed_torso = 0
    if skin_tris_parts:
        tris = np.concatenate(skin_tris_parts, axis=0)
        # Quantize vertex positions to merge UV-split vertices into topological surface
        q = np.round(skin_v * 10000.0).astype(np.int64)
        _, inv = np.unique(q, axis=0, return_inverse=True)
        edges = np.concatenate([inv[tris[:, [0, 1]]], inv[tris[:, [1, 2]]], inv[tris[:, [2, 0]]]], axis=0)
        edges_sorted = np.sort(edges, axis=1)
        uniq_e, counts = np.unique(edges_sorted, axis=0, return_counts=True)
        boundary_q_ids = np.unique(uniq_e[counts == 1].ravel())
        if boundary_q_ids.size > 0:
            # Map quantized ids back to representative world coordinates
            first_occ = np.empty(int(inv.max()) + 1, dtype=np.int64)
            first_occ[inv] = np.arange(len(skin_v))
            b_pts = skin_v[first_occ[boundary_q_ids]]
            # Torso/armpit/pelvis zone (excludes neck/head > 0.84H, hands, ankles < 0.48H)
            in_torso = (
                (b_pts[:, 1] >= y_min + 0.50 * height)
                & (b_pts[:, 1] <= y_min + 0.835 * height)
                & (np.abs(b_pts[:, 0]) <= 0.24 * height)
            )
            b_torso = b_pts[in_torso]
            if b_torso.size > 0:
                dists = np.linalg.norm(b_torso[:, None, :] - garment_v[None, :, :], axis=2).min(axis=1)
                exposed_torso = int((dists > 0.045).sum())
                in_armpit = (
                    (b_torso[:, 1] >= y_min + 0.68 * height)
                    & (b_torso[:, 1] <= y_min + 0.82 * height)
                    & (np.abs(b_torso[:, 0]) >= 0.075 * height)
                )
                if in_armpit.any():
                    exposed_armpit = int((dists[in_armpit] > 0.038).sum())

    assert exposed_armpit == 0, f"Detected {exposed_armpit} exposed armpit body-deletion boundary vertices"
    assert exposed_torso == 0, f"Detected {exposed_torso} exposed torso body-deletion boundary vertices"
    return {"exposed_armpit": exposed_armpit, "exposed_torso": exposed_torso}


def test_detected_outfit_archetype_classification():
    """Verify _detect_outfit produces valid enums for diverse real-world outfits."""
    import numpy as np
    import app.vision_analyzer as va

    h, w = 240, 140

    def _base_labels():
        lbl = np.zeros((h, w), dtype=np.uint8)
        lbl[20:46, 56:84] = 11  # face
        lbl[14:26, 54:86] = 2   # hair
        lbl[208:226, 50:66] = 9  # left shoe
        lbl[208:226, 74:90] = 10  # right shoe
        return lbl

    # 1) Dress midi A-line (ATR 7)
    img_d = np.full((h, w, 3), 235, dtype=np.uint8)
    lbl_d = _base_labels()
    lbl_d[48:178, 42:98] = 7  # midi dress
    lbl_d[178:208, 52:64] = 12
    lbl_d[178:208, 76:88] = 13
    out_d = va._detect_outfit(img_d, va._masks_from_labels(lbl_d), 14, 226, "female")
    assert out_d["fullbody_archetype"] == "dress_midi_aline"

    # 2) Sleeveless tank + pants
    img_t = np.full((h, w, 3), 235, dtype=np.uint8)
    lbl_t = _base_labels()
    lbl_t[48:110, 52:88] = 4  # narrow sleeveless torso
    lbl_t[50:115, 36:52] = 14  # bare left arm
    lbl_t[50:115, 88:104] = 15  # bare right arm
    lbl_t[110:208, 48:92] = 6  # pants
    out_t = va._detect_outfit(img_t, va._masks_from_labels(lbl_t), 14, 226, "female")
    assert out_t["top_archetype"] == "tank_sleeveless"

    # 3) Open cardigan + midi/maxi skirt (dual-color top + ATR 5 skirt)
    img_c = np.full((h, w, 3), 235, dtype=np.uint8)
    img_c[48:112, 58:82] = (240, 240, 240)  # bright inner blouse
    img_c[48:112, 34:56] = (175, 160, 145)  # light-tan outer cardigan left
    img_c[48:112, 84:106] = (175, 160, 145)  # light-tan outer cardigan right
    img_c[112:192, 38:102] = (55, 65, 85)
    lbl_c = _base_labels()
    lbl_c[48:112, 34:106] = 4  # long-sleeve upper_clothes
    lbl_c[112:192, 38:102] = 5  # midi skirt
    lbl_c[192:208, 52:64] = 12
    lbl_c[192:208, 76:88] = 13
    out_c = va._detect_outfit(img_c, va._masks_from_labels(lbl_c), 14, 226, "female")
    assert out_c["outerwear_archetype"] in ("cardigan_open", "denim_leather_jacket", "blazer_jacket")
    assert out_c["bottom_archetype"] == "skirt_midi_maxi"


@pytest.mark.parametrize(
    "case_name,gender,rise,outfit_override,expected_mats",
    [
        (
            "shirt_button_short",
            "male",
            "mid_rise",
            {
                "top_archetype": "shirt_button_short",
                "outerwear_archetype": "none",
                "bottom_archetype": "chinos_trousers",
                "fullbody_archetype": "none",
                "footwear_archetype": "loafers_dress",
                "hijab_detected": False,
            },
            ("MPFBTop", "MPFBBottom", "MPFBFootwear"),
        ),
        (
            "hoodie_and_joggers",
            "male",
            "mid_rise",
            {
                "top_archetype": "hoodie",
                "outerwear_archetype": "none",
                "bottom_archetype": "joggers",
                "fullbody_archetype": "none",
                "footwear_archetype": "sneakers_low",
                "hijab_detected": False,
            },
            ("MPFBTop", "MPFBBottom", "MPFBFootwear"),
        ),
        (
            "dress_midi_aline",
            "female",
            "mid_rise",
            {
                "top_archetype": "none",
                "outerwear_archetype": "none",
                "bottom_archetype": "none",
                "fullbody_archetype": "dress_midi_aline",
                "footwear_archetype": "sandals_flats",
                "hijab_detected": False,
            },
            ("MPFBFullbody", "MPFBFootwear"),
        ),
        (
            "cardigan_open_and_skirt_midi_maxi",
            "female",
            "mid_rise",
            {
                "top_archetype": "tshirt_vneck",
                "outerwear_archetype": "cardigan_open",
                "bottom_archetype": "skirt_midi_maxi",
                "fullbody_archetype": "none",
                "footwear_archetype": "boots_ankle",
                "hijab_detected": False,
            },
            ("MPFBTop", "MPFBOuterwear", "MPFBBottom", "MPFBFootwear"),
        ),
        (
            "tank_sleeveless_and_high_rise_jeans",
            "female",
            "high_rise",
            {
                "top_archetype": "tank_sleeveless",
                "outerwear_archetype": "none",
                "bottom_archetype": "jeans_slim",
                "fullbody_archetype": "none",
                "footwear_archetype": "heels",
                "hijab_detected": False,
            },
            ("MPFBTop", "MPFBBottom", "MPFBFootwear"),
        ),
    ],
)
def test_five_garment_archetypes_regression(
    monkeypatch,
    case_name: str,
    gender: str,
    rise: str,
    outfit_override: dict,
    expected_mats: tuple[str, ...],
):
    """Step 38: Verify 5 distinct garment archetypes end-to-end (zero armpit holes, size < 8MB, < 85s)."""
    import app.main as main_mod

    orig_analyze = main_mod.analyze_user_photo

    def _wrapped_analyze(*args, **kwargs):
        res = orig_analyze(*args, **kwargs)
        det = dict(res.get("detected_outfit") or {})
        det.update(outfit_override)
        res["detected_outfit"] = det
        return res

    monkeypatch.setattr(main_mod, "analyze_user_photo", _wrapped_analyze)

    photo_bytes = REALISTIC_FIXTURE.read_bytes() if REALISTIC_FIXTURE.is_file() else _make_patterned_user_photo()
    t0 = time.perf_counter()
    gen_data, glb = _generate(
        {
            "gender": gender,
            "cut": "slim" if "jeans_slim" in outfit_override.values() else "straight",
            "height_cm": "176" if gender == "male" else "166",
            "waist_cm": "80" if gender == "male" else "70",
            "hip_cm": "97" if gender == "male" else "96",
            "chest_cm": "98" if gender == "male" else "89",
            "rise": rise,
            "clothing_mode": "preserve_user",
        },
        photo=(f"{case_name}.jpg", photo_bytes, "image/jpeg"),
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 85.0, f"{case_name} exceeded 85s CPU budget: {elapsed:.2f}s"
    assert gen_data["size_bytes"] < 8_000_000, f"{case_name} GLB too large: {gen_data['size_bytes']}"

    det = gen_data.get("detected_outfit") or {}
    for k, expected_val in outfit_override.items():
        assert det.get(k) == expected_val, f"{case_name} detected_outfit[{k}]={det.get(k)!r} != {expected_val!r}"

    gltf = _assert_valid_glb(glb)
    _assert_no_wolf3d(gltf, glb)
    _assert_hair_brow_lash_alpha(gltf)
    lights = (gltf.get("extensions") or {}).get("KHR_lights_punctual", {}).get("lights", [])
    assert len(lights) >= 3, f"{case_name} expected >= 3 lights, got {len(lights)}"

    mat_names = {m.get("name", "") for m in gltf.get("materials", [])}
    for req_mat in expected_mats:
        assert req_mat in mat_names, f"{case_name} missing material {req_mat} in {sorted(mat_names)}"

    _assert_no_exposed_body_holes(glb)







