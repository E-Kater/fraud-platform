import json

import httpx
import pytest

from src.ml import inference
from src.ml.common import positive_probabilities


def test_triton_v2_preserves_batch_shape_and_version(monkeypatch: pytest.MonkeyPatch) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path.startswith("/v2/models/fraud_lightgbm/versions/17/")
        if request.method == "GET":
            return httpx.Response(200)
        body = json.loads(request.content)
        tensor = body["inputs"][0]
        assert tensor["name"] == "features"
        assert tensor["shape"] == [2, 9]
        assert tensor["datatype"] == "FP32"
        assert len(tensor["data"]) == 18
        return httpx.Response(
            200,
            json={
                "outputs": [
                    {
                        "name": "probabilities",
                        "shape": [2, 2],
                        "data": [0.8, 0.2, 0.1, 0.9],
                    }
                ]
            },
        )

    client = httpx.Client(base_url="http://triton.invalid", transport=httpx.MockTransport(handle))
    monkeypatch.setattr(inference.httpx, "Client", lambda **kwargs: client)
    model = inference.TritonModel("http://triton.invalid", "17")
    assert positive_probabilities(model, [[1.0] * 9, [2.0] * 9]) == [0.2, 0.9]
    model.close()
    assert client.is_closed
