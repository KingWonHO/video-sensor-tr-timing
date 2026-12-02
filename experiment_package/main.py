import argparse
import json
from mmev.config import Configuration, instantiate


# Run one configured experiment through the shared entry point.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--set', action='append', default=[])
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    config = Configuration.load(args.config, args.set)
    if args.dry_run:
        print(json.dumps(config, indent=2))
        return
    result = instantiate(config['experiment']).run()
    print(json.dumps(result, indent=2, default=str))


if __name__ == '__main__':
    main()
