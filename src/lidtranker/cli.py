"""Command-line entry point for LIDTRanker."""
import argparse
from pathlib import Path
import sys
import tarfile

from lidtranker.assets import default_model_dir, install_models


def _model_option(parser):
    parser.add_argument("--model-dir", type=Path, default=default_model_dir(),
                        help="Directory holding the installed model files.")


def _prediction_options(parser):
    _model_option(parser)
    parser.add_argument("--output", type=Path, help="Write CSV to this path instead of stdout.")


def _expand_cifs(inputs):
    cifs = []
    for path in inputs:
        if path.is_dir():
            cifs.extend(sorted(p for p in path.iterdir() if p.suffix.lower() == ".cif" and p.is_file()))
        else:
            cifs.append(path)
    return cifs


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--embeddings" in argv or "--cif" in argv:
        from lidtranker.inference import main as legacy_main
        return legacy_main(argv)

    parser = argparse.ArgumentParser(description="Rank crystal structures by relative laser-damage resistance.")
    commands = parser.add_subparsers(dest="command", required=True)

    setup = commands.add_parser("download-models", help="Install and verify the model files.")
    setup.add_argument("--archive", help="Data-and-weights directory, tar archive or HTTPS URL.")
    setup.add_argument("--embeddings-only", action="store_true", help="Install the ranker ensemble only.")
    _model_option(setup)

    predict = commands.add_parser("predict", help="Compare one CIF with the BaZnSnS4 reference.")
    predict.add_argument("cif", type=Path)
    _prediction_options(predict)

    compare = commands.add_parser("compare", help="Compare two crystal structures.")
    compare.add_argument("cifs", type=Path, nargs=2)
    _prediction_options(compare)

    rank = commands.add_parser("rank", help="Rank a group of CIFs.")
    rank.add_argument("inputs", type=Path, nargs="+", help="CIF paths or directories of CIF files.")
    rank.add_argument("--reference", action="store_true", help="Include the BaZnSnS4 reference.")
    _prediction_options(rank)

    embedding = commands.add_parser("rank-embeddings", help="Rank precomputed eg_mp embeddings.")
    embedding.add_argument("csv", type=Path)
    embedding.add_argument("--reference", action="store_true", help="Include the BaZnSnS4 reference.")
    _prediction_options(embedding)

    args = parser.parse_args(argv)
    try:
        if args.command == "download-models":
            model_dir = install_models(args.model_dir, args.archive, encoder=not args.embeddings_only)
            print(f"Model files verified in {model_dir}")
            return

        from lidtranker.predictor import Predictor
        model = Predictor(args.model_dir)
        if args.command == "predict":
            result = model.predict(args.cif)
        elif args.command == "compare":
            result = model.compare(*args.cifs)
        elif args.command == "rank":
            result = model.rank(_expand_cifs(args.inputs), reference=args.reference)
        else:
            result = model.rank_embeddings(args.csv, reference=args.reference)
        if args.output:
            result.to_csv(args.output, index=False)
        else:
            print(result.to_csv(index=False), end="")
    except (OSError, ValueError, KeyError, tarfile.TarError) as exc:
        parser.exit(2, f"lidtranker: {exc}\n")


if __name__ == "__main__":
    main()
