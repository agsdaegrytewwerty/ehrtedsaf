# H3 reference-to-video on RTX 5090

The [encoder and renderer](workflows/) each use one RTX 5090. Both download their [model files](models.json) on first start.

Use Python 3.10+ and run commands from this directory. Set `IMAGE_TAG` to a tag in a registry that Salad can access.

```sh
docker buildx build --platform linux/amd64 --target runtime --tag "$IMAGE_TAG" --push .
```

Set `SALAD_ORG`, `SALAD_PROJECT` and `H3_IMAGE` (the image reference pinned by digest). Keep `SALAD_API_KEY` on the client.

```sh
python3 salad.py plan
python3 salad.py create
```

Configure private registry access before starting. **Starting the groups incurs charges.**

```sh
python3 salad.py start
python3 salad.py status
```

Set `H3_ENCODER_URL` and `H3_RENDER_URL` to the HTTPS gateways shown by `status`. Once both groups are ready, run a test.

```sh
python3 run_pipeline.py --image smoke-reference.png \
  --prompt 'The windmill in <Picture 1> turns slowly.' --output smoke.mp4
```

Run `python3 salad.py stop` when finished, including after a failed test.

[Build file](Dockerfile) · [Validation status](VALIDATION.md)
