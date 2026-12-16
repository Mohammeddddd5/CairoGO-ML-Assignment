# CairoGo service

1. Keep your final `predict.py` and its model/config artifacts at the team ZIP root.
2. Complete/verify `service/app.py`.
3. Test `GET /health` and `POST /predict`.
4. Build the Docker image from the team submission root: `docker build -f service/Dockerfile -t cairogo-team .`
5. Run it with a published port: `docker run --rm -p 8000:8000 cairogo-team`
6. Open `http://127.0.0.1:8000/docs` (not `http://0.0.0.0:8000/docs`).
7. Public deployment is optional and ungraded.

> If you map a different host port, e.g. `-p 8001:8000`, open `http://127.0.0.1:8001/docs`.
> `docker ps` must show `0.0.0.0:8000->8000/tcp` under PORTS. If it only shows `8000/tcp`, the port is exposed but not published, so the browser cannot connect.

