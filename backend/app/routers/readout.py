from __future__ import annotations

import httpx
from fastapi import APIRouter, HTTPException

from ..dependencies import SampleDep, SettingsDep
from ..schemas import ReadoutRequest, SteerRequest
from ..services import describe as dsvc
from ..services import readout as svc
from .activations import check_box
from .describe import NOT_RUNNING

router = APIRouter(prefix="/api", tags=["readout"])


def _call(fn):
    """Run one model-server call and turn its failures into HTTP errors the viewer can show."""
    try:
        return fn()
    except (httpx.ConnectError, httpx.ConnectTimeout):
        raise HTTPException(503, NOT_RUNNING)
    except httpx.TimeoutException:
        raise HTTPException(504, "the model server took too long to answer")
    except httpx.HTTPStatusError as e:
        detail = e.response.text[:300]
        if "NLA is not loaded" in detail:
            raise HTTPException(503, "the model server runs without the NLA (--no-nla); restart it with: sbatch scripts/model_server.sbatch")
        raise HTTPException(502, f"model server error {e.response.status_code}: {detail}")


def _image_and_url(sample, condition: str, settings):
    rel = (sample.data.get("images") or {}).get(condition)
    if not rel:
        raise HTTPException(404, f"sample {sample.id!r} has no image for condition {condition!r}")
    url = dsvc.model_url(settings)
    if not url:
        raise HTTPException(503, NOT_RUNNING)
    return settings.data_path / rel, url


@router.post("/samples/{sample_id}/readout")
def readout(sample: SampleDep, body: ReadoutRequest, settings: SettingsDep) -> dict:
    """HW4: what the layer-20 activation of a drawn region says. The HW2 and HW3 probes give a class; the frozen NLA,
    through MapNLA's AV-map, gives an explanation in words; the unaligned NLA is the baseline."""
    check_box(body.geometry)
    key = svc.key_for(sample.id, body.condition, body.geometry)
    if (hit := svc.cached(key)) is not None:
        return hit
    path, url = _image_and_url(sample, body.condition, settings)
    raw = _call(lambda: svc.fetch_explain(path, body.geometry, url))
    return svc.store(key, svc.readout(raw))


@router.post("/samples/{sample_id}/steer")
def steer(sample: SampleDep, body: SteerRequest, settings: SettingsDep) -> dict:
    """HW4: edit the explanation, turn the edit into a direction in layer 20, and ask the VLM about the red box again."""
    check_box(body.geometry)
    text, edited = body.explanation.strip(), body.edited.strip()
    if not text or not edited:
        raise HTTPException(422, "both the explanation and the edited explanation are needed")
    if text == edited:
        raise HTTPException(422, "the edited explanation is the same as the original: change a word first")
    if len(text) > svc.MAX_TEXT or len(edited) > svc.MAX_TEXT:
        raise HTTPException(422, f"explanations are limited to {svc.MAX_TEXT} characters")
    if not 0 < body.alpha <= 4:
        raise HTTPException(422, "alpha must be in (0, 4]")
    path, url = _image_and_url(sample, body.condition, settings)
    return _call(lambda: svc.fetch_steer(path, body.geometry, url, text, edited, body.alpha))
