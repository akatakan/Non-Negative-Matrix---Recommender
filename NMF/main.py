import argparse

from utils.recommender import load_data, recommend, train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", type=int, default=67)
    parser.add_argument("--rank", type=int, default=55)
    parser.add_argument("--genre", action="append", default=[])
    args = parser.parse_args()
    movies, ratings = load_data()
    rows, weight = recommend(movies, ratings, train(ratings, args.rank),
                             args.user, genres=args.genre, n=5)
    print(f"Kullanıcı {args.user} | CF ağırlığı {weight:.0%}")
    print(rows[["moviename", "hybrid"]].to_string(index=False))


if __name__ == "__main__":
    main()

