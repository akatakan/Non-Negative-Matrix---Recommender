"""JSON API for the React UI: python api.py, then npm run dev in web/."""
import json
import sys
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread
from urllib.parse import urlparse

from utils.recommender import load_data, recommend, train
from utils.util import read_dat

movies, ratings = load_data()
users = read_dat(Path(__file__).parent / "ml-1m/users.dat", ";",
                 ["user_id", "gender", "age", "occupation", "zip"]).set_index("user_id")
counts = ratings.movie_id.value_counts()
META = {
    "genres": sorted(movies.genre.str.get_dummies("|").columns),
    "users": sorted(int(u) for u in ratings.user_id.unique()),
    # [id, name, genre, rating count]; the count drives the "popular films" picker
    "movies": [[int(i), r.moviename, r.genre, int(counts.get(i, 0))] for i, r in movies.iterrows()],
}


@lru_cache(maxsize=2)
def trained(rank):
    return train(ratings, rank)


training = Lock()


def model_for(rank):
    with training:  # slider drags must not start parallel trainings
        return trained(rank)


def rows_of(frame, *columns):
    return [{"id": int(i), **{c: (None if v != v else v) for c, v in zip(columns, r)}}
            for i, r in zip(frame.index, frame[list(columns)].itertuples(index=False))]


def user_info(user):
    info = users.loc[user]
    history = ratings.loc[ratings.user_id == user].join(movies, on="movie_id")
    history = history.set_index("movie_id").sort_values("rating", ascending=False)
    return {"gender": info.gender, "age": int(info.age),
            "history": rows_of(history, "moviename", "genre", "rating")}


def recommendations(body):
    rank = min(120, max(5, int(body.get("rank", 55))))
    user = body.get("user")
    feedback = {int(k): float(v) for k, v in body["feedback"].items()} if user is None else None
    frame, weight = recommend(movies, ratings, model_for(rank), user and int(user), feedback,
                              body.get("genres", []), min(50, int(body.get("n", 10))),
                              max(1, int(body.get("k", 10))))
    return {"weight": weight, "rows": rows_of(frame, "moviename", "genre", "hybrid", "cb", "cf")}


class Handler(BaseHTTPRequestHandler):
    def send(self, status, payload):
        data = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def handle_route(self, route):
        try:
            self.send(200, route())
        except (KeyError, ValueError, TypeError) as error:
            self.send(400, {"error": str(error)})

    def do_GET(self):
        path = urlparse(self.path).path.strip("/").split("/")
        if path == ["api", "meta"]:
            self.handle_route(lambda: META)
        elif path[:2] == ["api", "users"] and len(path) == 3 and path[2].isdigit():
            self.handle_route(lambda: user_info(int(path[2])))
        else:
            self.send(404, {"error": "not found"})

    def do_POST(self):
        if urlparse(self.path).path != "/api/recommend":
            return self.send(404, {"error": "not found"})
        length = int(self.headers.get("Content-Length", 0))
        self.handle_route(lambda: recommendations(json.loads(self.rfile.read(length) or b"{}")))


if __name__ == "__main__":
    Thread(target=model_for, args=(55,), daemon=True).start()  # warm the default model
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print(f"API http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
