import argparse

from wait import campaign

parser = argparse.ArgumentParser()
parser.add_argument("module", nargs="?")
parser.add_argument("phase", nargs="?")
parser.add_argument("--base")
parser.add_argument("--ledger")
parser.add_argument("--reap", action="store_true")
args = parser.parse_args()

if args.reap:
    print("reaped %d orphaned workdirs" % campaign.reap(args.base, args.ledger))
else:
    campaign.run(args.module, args.phase, args.base, args.ledger)
