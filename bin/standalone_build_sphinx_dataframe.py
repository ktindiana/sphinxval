"""
WRITE SPHINX_evaluated FROM THE PARTITIONS TO A CSV FILE: ALL ROWS, OR ONLY ONE MODEL, ENERGY
CHANNEL AND/OR THRESHOLD. RUN FROM THE sphinxval FOLDER:

    python bin/standalone_build_sphinx_dataframe.py --List
    python bin/standalone_build_sphinx_dataframe.py
    python bin/standalone_build_sphinx_dataframe.py --Model "SEPMOD" --EnergyChannel "min.10.0.max.-1.0.units.MeV" \
        --Threshold "threshold.10.0.units.1 / (cm2 s sr)"

--List SHOWS THE MODEL, ENERGY CHANNEL, AND FLUX THRESHOLD NAMES TO USE.
"""

import sphinxval.utils.match          # IMPORT FIRST TO AVOID A CIRCULAR IMPORT
import argparse
import glob
import logging
import os

import pandas as pd
import pyarrow.parquet as pq

from sphinxval.utils import config as cfg
from sphinxval.utils import partition_io
from sphinxval.utils import validation
from sphinxval.utils import validation_json_handler as vjson

#Create logger
logger = logging.getLogger(__name__)

KEY_COLUMNS = ['Model', 'Energy Channel Key', 'Threshold Key']

# SAME ROW ORDER AS THE OLD SPHINX_evaluated DATAFRAME
SORT_COLUMNS = ['Model', 'Energy Channel Key', 'Threshold Key', 'Prediction Window Start', 'Forecast Issue Time']


parser = argparse.ArgumentParser()
parser.add_argument("--PartitionPath", type=str, default=None,
        help=("Directory holding partitioned SPHINX data. If not given, "
            "config.partitionpath (as set in config.py) is used."))
parser.add_argument("--OutputDir", type=str, default=None,
        help=("Directory for the csv file. If not given, the csv folder of "
            "config.outpath (where sphinxval wrote SPHINX_evaluated.csv) is used."))
parser.add_argument("--Model", type=str, default=None,
        help="Only rows for this model (exact 'Model' value).")
parser.add_argument("--EnergyChannel", type=str, default=None,
        help="Only rows for this energy channel (exact 'Energy Channel Key' value).")
parser.add_argument("--Threshold", type=str, default=None,
        help="Only rows for this threshold (exact 'Threshold Key' value).")
parser.add_argument("--List", action="store_true",
        help="List every model, energy channel and threshold with its number of rows, then stop.")
parser.add_argument("--StartDate", type=str, default=None,
        help="Extract a date range from the SPHINX dataframe.")
parser.add_argument("--EndDate", type=str, default=None,
        help="Extract a date range from the SPHINX dataframe.")



def partition_files(partitionpath):
    """ LIST THE SPHINX_evaluated PARTITION FILES """
    files = sorted(glob.glob(os.path.join(partitionpath, 'SPHINX_evaluated', '*.parquet')))
    if not files:
        raise FileNotFoundError('No SPHINX_evaluated partition files in ' + partitionpath)
    return files

def all_columns(files):
    """ ALL COLUMN NAMES FOUND IN THE PARTITION FILES, IN ORDER OF FIRST APPEARANCE """
    columns = []
    for f in files:
        for name in pq.read_schema(f).names:
            if name not in columns:
                columns.append(name)
    return columns


def list_keys(partitionpath=None):
    """ COUNT THE ROWS FOR EACH MODEL, ENERGY CHANNEL AND THRESHOLD """
    partitionpath = partitionpath or cfg.partitionpath
    frames = [partition_io._read_table_safe(f, columns=KEY_COLUMNS)[0]
        for f in partition_files(partitionpath)]
    keys = pd.concat(frames, ignore_index=True)
    return keys.groupby(KEY_COLUMNS, dropna=False).size().rename('Rows').reset_index()


def csv_name(model=None, energy_key=None, thresh_key=None):
    """ FILE NAME, BUILT LIKE THE *_selections_* FILE NAMES """
    name = 'SPHINX_evaluated'
    if model is not None:
        name += '_' + model
    if energy_key is not None:
        name += '_' + energy_key.strip()
    if thresh_key is not None:
        name += '_' + validation.make_thresh_fname(thresh_key)
    return name + '.csv'


def write_evaluated_csv(partitionpath=None, outdir=None, model=None, energy_key=None,
    thresh_key=None, startdate=None, enddate=None):
    """ Write SPHINX_evaluated to a csv file.

        WITHOUT FILTERS, THE PARTITION FILES ARE WRITTEN ONE AT A TIME TO SAVE MEMORY. THE FULL
        HISTORY IS LARGE, SO CHECK DISK SPACE FIRST. WITH FILTERS, THE MATCHING ROWS ARE SORTED LIKE
        THE OLD SPHINX_evaluated DATAFRAME.

    INPUT:

        :partitionpath: (string) directory holding the partitions (default config.partitionpath)
        :outdir: (string) directory for the csv (default the csv folder of config.outpath)
        :model: (string) exact 'Model' value, or None for all models
        :energy_key: (string) exact 'Energy Channel Key' value, or None for all channels
        :thresh_key: (string) exact 'Threshold Key' value, or None for all thresholds

    OUTPUT:

        :filepath: (string) the csv written, or None if no rows matched
        :nrows: (int) number of rows written
    """
    partitionpath = partitionpath or cfg.partitionpath
    outdir = outdir or os.path.join(cfg.outpath, 'csv')
    os.makedirs(outdir, exist_ok=True)
    files = partition_files(partitionpath)
    columns = all_columns(files)
    filepath = os.path.join(outdir, csv_name(model, energy_key, thresh_key))
    temppath = filepath + '.partial'

    if startdate != None and enddate != None:
        startdate = vjson.str_to_datetime(startdate)
        enddate = vjson.str_to_datetime(enddate)

    if model is None and energy_key is None and thresh_key is None:
        nrows = 0
        for i, f in enumerate(files):
            frame = partition_io._read_table_safe(f)[0].reindex(columns=columns)
            
            if not pd.isnull(startdate) and not pd.isnull(enddate):
                # Filter entries between start_date and end_date (inclusive)
                frame_dates = pd.to_datetime(frame['Prediction Window End'])
                mask = (frame_dates >= pd.to_datetime(startdate)) & (frame_dates < pd.to_datetime(enddate))
                frame = frame.loc[mask]
            
            frame.to_csv(temppath, mode='w' if i == 0 else 'a', header=(i == 0), index=False)
            nrows += len(frame)
            logger.info('Wrote %d rows from %s' % (len(frame), os.path.basename(f)))
            del frame
    else:
        df = partition_io.read_partitions_for_keys(partitionpath, 'SPHINX_evaluated', model,
            energy_key, thresh_key)
        if df.empty:
            logger.warning('No SPHINX_evaluated rows match model %s, energy channel %s, threshold %s'
                % (model, energy_key, thresh_key))
            return None, 0
        df = df.reindex(columns=columns)
        df = df.sort_values(by=SORT_COLUMNS, ascending=True)
        
        #IF DATES ARE SPECIFIED
        #Extract forecasts with the prediction windows overlapping with the startdate and
        #completely contained within the enddate - simulates how SPHINX would process forecasts
        #in real time, assuming the time before the startdate was covered and the time after
        #the end date was not available yet.
        if not pd.isnull(startdate) and not pd.isnull(enddate):
            df = df.loc[(df['Prediction Window End'] >= startdate) & (df['Prediction Window End'] < enddate)]
            
        df.to_csv(temppath, index=False)
        nrows = len(df)

    os.replace(temppath, filepath)
    logger.info('Wrote %d rows to %s' % (nrows, filepath))
    return filepath, nrows


if __name__ == "__main__":
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
    if args.List:
        with pd.option_context('display.max_rows', None, 'display.max_colwidth', None,
            'display.width', 250):
            print(list_keys(args.PartitionPath).to_string(index=False))
    else:
        filepath, nrows = write_evaluated_csv(args.PartitionPath, args.OutputDir, args.Model,
            args.EnergyChannel, args.Threshold, args.StartDate, args.EndDate)
        if filepath is None:
            print('No rows match; nothing written. --List shows the exact values to use.')
        else:
            print('%d rows written to %s' % (nrows, filepath))
