# This script is not part of the main TNCF source code.
# It's an independent script that is run separately to perform pre-processing on the various datasets used by TNCF.
import argparse
from datetime import datetime, timezone
from time import time

def movielens_100k():
    with open("data/movielens-100k/ratings.csv") as f_in, open("data/movielens-100k/ratings_temporal.csv", "w") as f_out:
        i = 0
        for line in f_in:
            if line == "":
                break
            # The first line is always reserved for the headers for clarity
            if i > 0:
                splits = line.split(",")
                timestamp = int(splits[3]) # timestamp in UNIX epoch seconds
                date = datetime.fromtimestamp(timestamp, tz=timezone.utc)
                new_line = line.strip() + "," + str(date.hour) + "," + str(date.isoweekday() % 7) + "," + str(date.day) + "\n"
                f_out.write(new_line)
                i += 1
            else:
                new_line = line.strip() + ",hod,dow,dom\n"
                f_out.write(new_line)
                i += 1

def movielens_1m():
    with open("data/movielens-1m/ratings.dat") as f_in, open("data/movielens-1m/ratings_temporal.dat", "w") as f_out:
        i = 0
        for line in f_in:
            if line == "":
                break

            splits = line.split("::")
            timestamp = int(splits[3]) # timestamp in UNIX epoch seconds
            date = datetime.fromtimestamp(timestamp, tz=timezone.utc)
            new_line = line.strip() + "::" + str(date.hour) + "::" + str(date.isoweekday() % 7) + "::" + str(date.day) + "\n"
            f_out.write(new_line)
            i += 1

def foursquare_tokyo():
    with open("data/foursquare_tsmc2014/dataset_TSMC2014_TKY.txt", encoding='utf-8', errors='replace') as f_in, open("data/foursquare_tsmc2014/tokyo_temporal.txt", "w") as f_out:
        i = 0
        for line in f_in:
            if line == "":
                break
            splits = line.split("\t")
            timestamp = splits[7].strip() # timestamp in Tue Apr 03 18:17:18 +0000 2012 format
            date = datetime.strptime(timestamp, '%a %b %d %H:%M:%S %z %Y') # Interaction is saved in UTC despite being in Japan
            new_line = line.strip() + "\t" + str(date.hour) + "\t" + str(date.isoweekday() % 7) + "\t" + str(date.day) + "\n"
            f_out.write(new_line)
            i += 1

parser = argparse.ArgumentParser(description="Preprocess datasets for TNCF")
parser.add_argument("--dataset", type=str, default="movielens-100k", help="movielens-100k, movielens-1m, foursquare-tokyo (default is movielens-100k)")

args = parser.parse_args()

if args.dataset == "movielens-1m":
    movielens_1m()
elif args.dataset == "foursquare-tokyo":
    foursquare_tokyo()
else:
    movielens_100k()

