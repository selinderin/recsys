```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -v                          # 38 tests
uvicorn api.main:app --reload      # open http://127.0.0.1:8000/docs
```


## Models

| Group | Models |
|---|---|
| Non-model heuristics | Popular, Trending (time-decayed popularity), GenrePopular, WatchedNext ("people watched this next") |
| Classic | ContentBased, UserKNN, ItemKNN, PureSVD (matrix factorisation), Hybrid |
| Modern | HSTU generative sequential recommender |

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Service status |
| GET | `/models` | Available models |
| GET | `/movies/{movie_id}` | Movie details |
| GET | `/recommend/{user_id}?model=HSTU&k=10` | Personal recommendations |
| POST | `/recommend/history` | Recommendations from a list of watched movies (new or anonymous users) |
| POST | `/recommend/cold-start` | Recommendations from favourite genres (onboarding survey) |
| GET | `/similar/{movie_id}` | "You might also like" |
| GET | `/watched-next/{movie_id}` | "People who watched this watched next" |
| GET | `/popular?genre=Comedy&trending=true` | Popular or trending movies |
| POST | `/feedback` | Log click / watch / skip events |
| GET | `/monitoring` | Latency, error rate, CTR, watch rate, coverage |