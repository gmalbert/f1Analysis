import fastf1
import pandas as pd
from fastf1.ergast import Ergast
from fastf1.req import RateLimitExceededError
from os import path
import os
from datetime import date, timedelta
import datetime
from tempfile import NamedTemporaryFile
import numpy as np

DATA_DIR = 'data_files/'

current_year = datetime.datetime.now().year

# Ensure cache directory exists (FastF1 requires it)
cache_dir = path.join(DATA_DIR, 'f1_cache')
os.makedirs(cache_dir, exist_ok=True)

# Enable FastF1 caching
fastf1.Cache.enable_cache(cache_dir)

# Initialize Ergast API
ergast = Ergast(result_type='pandas', auto_cast=True)

drivers = pd.read_json(path.join(DATA_DIR, 'f1db-drivers.json'))
# Exclude 'jos-verstappen' as he is not Max Verstappen
drivers = drivers[drivers['id'] != 'jos-verstappen']

active_drivers = pd.read_csv(path.join(DATA_DIR, 'active_drivers.csv'), sep='\t')
constructors = pd.read_json(path.join(DATA_DIR, 'f1db-constructors.json')) 
race_results = pd.read_json(path.join(DATA_DIR, 'f1db-races-race-results.json'))

# Path to the qualifying results CSV
csv_path = path.join(DATA_DIR, 'all_qualifying_races.csv')

def add_teammate_delta(df, group_cols, value_col, new_col):
    """
    Adds a column with the difference between each driver's value_col and their teammate's for each group.
    Computes, for each row, the difference between the driver's value and the mean of their teammates'
    values within the same group (group_cols). Keeps any stored delta where the data
    needed to recalculate it is missing.
    """
    # Create a canonical numeric series for the value to use
    vals = pd.to_numeric(df[value_col], errors='coerce') if value_col in df.columns else pd.Series([np.nan]*len(df), index=df.index)

    # per-group count of non-null values and sum
    team_count = df.groupby(group_cols)[vals.name if hasattr(vals, 'name') else value_col].transform(lambda s: pd.to_numeric(s, errors='coerce').notna().sum())
    team_sum = df.groupby(group_cols)[vals.name if hasattr(vals, 'name') else value_col].transform(lambda s: pd.to_numeric(s, errors='coerce').fillna(0).sum())

    # compute teammates' mean excluding self: (team_sum - my_val) / (team_count - 1)
    my_val = vals
    other_mean = pd.Series(index=df.index, dtype='float')
    valid_mask = (team_count > 1) & my_val.notna()
    other_mean.loc[valid_mask] = (team_sum.loc[valid_mask] - my_val.loc[valid_mask]) / (team_count.loc[valid_mask] - 1)

    # teammate delta = my_val - other_mean
    teammate_delta = pd.Series(index=df.index, dtype='float')
    teammate_delta.loc[valid_mask] = my_val.loc[valid_mask] - other_mean.loc[valid_mask]
    if new_col in df.columns:
        teammate_delta = teammate_delta.fillna(df[new_col])

    df[new_col] = teammate_delta
    return df


# Load existing qualifying results if they exist
if os.path.exists(csv_path):
    processed_df = pd.read_csv(csv_path, sep='\t')
    # Mark any (Year, Round) already present in the CSV as processed.
    # We do NOT require qualifying times to be non-null - if the row exists we've already
    # attempted that session and don't want to hit the API again. Sessions where times
    # ended up null (e.g. due to a schema migration) will stay null until explicitly re-run.
    if not processed_df.empty:
        processed_sessions = set(
            zip(processed_df['Year'].astype(int), processed_df['Round'].astype(int))
        )
    else:
        processed_sessions = set()
else:
    processed_df = pd.DataFrame()
    processed_sessions = set()

# Initialize list to store new qualifying results
qualifying_results_list = []

today = datetime.datetime.now().date()

# Load races reference table (if not already loaded)
races = pd.read_json(path.join(DATA_DIR, 'f1db-races.json'))

# Make sure column names match for merging
races = races.rename(columns={'year': 'Year', 'round': 'Round', 'id': 'raceId'})

# Loop through all seasons and rounds
# FastF1 data is available from 2018 onwards
# Process all years from 2018 to current year
rate_limit_hit = False
for i in range(2018, current_year + 1):
    if rate_limit_hit:
        print(f"Stopped processing at year {i} due to rate limit. Re-run script to continue.")
        break
    
    try:
        season_schedule = ergast.get_race_schedule(season=i)
    except RateLimitExceededError as e:
        print(f"\nRate limit hit while fetching schedule for {i}: {e}")
        print(f"Saving {len(qualifying_results_list)} sessions processed so far...")
        rate_limit_hit = True
        break
    except Exception as e:
        print(f"Failed to get schedule for {i}: {e}")
        continue
    
    total_rounds = len(season_schedule)

    for round_number in range(1, total_rounds + 1):
        if rate_limit_hit:
            break
        session_key = (i, round_number)
        if session_key in processed_sessions:
            print(f"Skipping session: {session_key} (already processed)")
            continue

        # Get the qualifying date for this round
        try:
            # Some future-season schedule rows may have NaN for the round; coerce to numeric safely.
            round_series = pd.to_numeric(season_schedule['round'], errors='coerce')
            race_row = season_schedule[round_series == round_number]
            if race_row.empty:
                continue

            qual_date_col = None
            # Try to find a qualifying date column
            for col in race_row.columns:
                if 'qualifying' in col.lower() and 'date' in col.lower():
                    qual_date_col = col
                    break
            if qual_date_col is None:
                # Fallback to race date if qualifying date not present
                qual_date_col = [col for col in race_row.columns if 'date' in col.lower()][0]

            qual_date_ts = pd.to_datetime(race_row.iloc[0][qual_date_col], errors='coerce')
            if pd.isna(qual_date_ts):
                print(f"Skipping round {round_number} for {i}: missing qualifying/race date in schedule")
                continue

            qual_date = qual_date_ts.date()
        except Exception as e:
            # When the API returns unexpected data (e.g., NaN round numbers), skip gracefully.
            print(f"Skipping round {round_number} for {i}: could not determine qualifying date ({e})")
            continue

        # Only process sessions more than 3 days in the future (allow upcoming sessions within 3 days)
        days_until = (qual_date - today).days
        print(f"Session {session_key} qualifying date: {qual_date} (days until: {days_until})")
        if days_until > 3:
            print(f"Skipping session: {session_key} (qualifying more than 3 days in the future)")
            continue

        try:
            # Load the qualifying session
            qualifying = fastf1.get_session(i, round_number, 'Q')
            qualifying.load()
            
            # Get qualifying results as a DataFrame (session-level summary)
            qualifying_results = qualifying.results
            
            # ENHANCED: Get all individual qualifying laps for granular analysis
            qualifying_laps = qualifying.laps
            
            # Calculate per-driver lap-level statistics from all qualifying laps
            driver_lap_stats = []
            for driver_abbrev in qualifying_results['Abbreviation'].unique():
                driver_laps = qualifying_laps[qualifying_laps['Driver'] == driver_abbrev]
                
                if len(driver_laps) == 0:
                    continue
                    
                # Get valid laps (not deleted, with lap time)
                valid_laps = driver_laps[
                    (~driver_laps['Deleted']) & 
                    (driver_laps['LapTime'].notna()) &
                    (driver_laps['Sector1Time'].notna()) &
                    (driver_laps['Sector2Time'].notna()) &
                    (driver_laps['Sector3Time'].notna())
                ]
                
                stats = {
                    'DriverNumber': driver_laps.iloc[0]['DriverNumber'],
                    'Abbreviation': driver_abbrev,
                    'total_qualifying_laps': len(driver_laps),
                    'valid_laps': len(valid_laps),
                    'deleted_laps': len(driver_laps[driver_laps['Deleted'] == True]),
                }
                
                if len(valid_laps) > 0:
                    # Convert timedelta to seconds for calculations
                    lap_times_sec = valid_laps['LapTime'].dt.total_seconds()
                    s1_times_sec = valid_laps['Sector1Time'].dt.total_seconds()
                    s2_times_sec = valid_laps['Sector2Time'].dt.total_seconds()
                    s3_times_sec = valid_laps['Sector3Time'].dt.total_seconds()
                    
                    # Best sector times (could be from different laps)
                    stats['best_sector1_sec'] = s1_times_sec.min()
                    stats['best_sector2_sec'] = s2_times_sec.min()
                    stats['best_sector3_sec'] = s3_times_sec.min()
                    
                    # Theoretical best lap (best S1 + best S2 + best S3)
                    stats['theoretical_best_lap'] = stats['best_sector1_sec'] + stats['best_sector2_sec'] + stats['best_sector3_sec']
                    
                    # Actual best lap time
                    stats['actual_best_lap'] = lap_times_sec.min()
                    
                    # Consistency metrics
                    stats['lap_time_std'] = lap_times_sec.std() if len(lap_times_sec) > 1 else 0
                    stats['sector1_std'] = s1_times_sec.std() if len(s1_times_sec) > 1 else 0
                    stats['sector2_std'] = s2_times_sec.std() if len(s2_times_sec) > 1 else 0
                    stats['sector3_std'] = s3_times_sec.std() if len(s3_times_sec) > 1 else 0
                    
                    # Average sector times
                    stats['avg_sector1_sec'] = s1_times_sec.mean()
                    stats['avg_sector2_sec'] = s2_times_sec.mean()
                    stats['avg_sector3_sec'] = s3_times_sec.mean()
                    
                    # Tire compound (take most common compound used)
                    if 'Compound' in valid_laps.columns:
                        stats['primary_compound'] = valid_laps['Compound'].mode()[0] if len(valid_laps['Compound'].mode()) > 0 else None
                    
                    # Delta between theoretical best and actual best (shows consistency)
                    stats['theoretical_gap'] = stats['actual_best_lap'] - stats['theoretical_best_lap']
                else:
                    # No valid laps - set to NaN
                    for key in ['best_sector1_sec', 'best_sector2_sec', 'best_sector3_sec', 
                               'theoretical_best_lap', 'actual_best_lap', 'lap_time_std',
                               'sector1_std', 'sector2_std', 'sector3_std',
                               'avg_sector1_sec', 'avg_sector2_sec', 'avg_sector3_sec',
                               'primary_compound', 'theoretical_gap']:
                        stats[key] = np.nan
                
                driver_lap_stats.append(stats)
            
            # Convert to DataFrame
            lap_stats_df = pd.DataFrame(driver_lap_stats)
            
            # Merge lap stats with qualifying results
            qualifying_results = pd.merge(
                qualifying_results,
                lap_stats_df,
                on=['DriverNumber', 'Abbreviation'],
                how='left'
            )
            
            # Add metadata
            print(f"Processed {len(qualifying_results)} drivers with lap-level statistics")
            if isinstance(qualifying_results, pd.DataFrame):
                qualifying_results['Round'] = round_number
                qualifying_results['Year'] = i
                qualifying_results['Event'] = qualifying.event['EventName']
                qualifying_results_list.append(qualifying_results)
        except RateLimitExceededError as e:
            print(f"\nRate limit hit at session ({i}, {round_number}): {e}")
            print(f"Saving {len(qualifying_results_list)} sessions processed so far...")
            rate_limit_hit = True
            break
        except Exception as e:
            if not isinstance(e, RateLimitExceededError):
                print(f"Skipping round {round_number} for {i}: {e}")
            continue

qualifying = processed_df
if qualifying_results_list:
    new_results = pd.concat(qualifying_results_list, ignore_index=True)
    for segment in ('Q1', 'Q2', 'Q3'):
        if segment in new_results:
            new_results[f'{segment}_sec'] = pd.to_timedelta(new_results[segment]).dt.total_seconds()
    qualifying = pd.concat([processed_df, new_results], ignore_index=True)

if qualifying.empty:
    print("No qualifying data to process.")
    exit(0)

# Keep existing values and fill blanks from FastF1 before dropping source columns.
id_columns = ['driverId', 'constructorId']
column_mapping = {
    'DriverId': 'driverId',
    'TeamId': 'constructorId',
    'TeamName': 'constructorName',
    'Q1_sec': 'q1_sec',
    'Q2_sec': 'q2_sec',
    'Q3_sec': 'q3_sec',
}
for column in ['DriverId', 'TeamId', *id_columns]:
    if column in qualifying:
        qualifying[column] = qualifying[column].astype('string').str.strip().replace('', pd.NA)
for source, target in column_mapping.items():
    if source in qualifying:
        if target in qualifying:
            qualifying[target] = qualifying[target].fillna(qualifying[source])
            qualifying = qualifying.drop(columns=source)
        else:
            qualifying = qualifying.rename(columns={source: target})
for column in id_columns:
    if column not in qualifying:
        qualifying[column] = pd.Series(pd.NA, index=qualifying.index, dtype='string')
qualifying['driverId'] = qualifying['driverId'].replace({'jos-verstappen': 'max-verstappen'})

qualifying['DriverNumber'] = qualifying['DriverNumber'].astype('string')
if qualifying_results_list and not processed_df.empty:
    qualifying = qualifying.groupby(['Year', 'Round', 'DriverNumber'], as_index=False, dropna=False).first()

races_sub = races[['Year', 'Round', 'raceId']].rename(columns={'raceId': 'raceId_ref'})
qualifying = qualifying.merge(races_sub, on=['Year', 'Round'], how='left', validate='many_to_one')
race_ids = qualifying.pop('raceId_ref')
qualifying['raceId'] = qualifying['raceId'].fillna(race_ids) if 'raceId' in qualifying else race_ids

missing_ids = qualifying[id_columns].isna().any(axis=1)
if missing_ids.any():
    qualifying_reference = pd.read_json(path.join(DATA_DIR, 'f1db-races-qualifying-results.json'))
    # Race results also cover drivers absent from the qualifying classification.
    for results in (qualifying_reference, race_results):
        reference = results.rename(columns={'driverNumber': 'DriverNumber'}).astype({'DriverNumber': 'string'})
        for key in (['raceId', 'driverId'], ['raceId', 'DriverNumber']):
            columns = list(dict.fromkeys([*key, *id_columns]))
            lookup = reference[columns].dropna().drop_duplicates()
            lookup = lookup.loc[~lookup.duplicated(key, keep=False)].set_index(key)
            candidates = qualifying.loc[missing_ids, columns].join(lookup, on=key, rsuffix='_ref')
            # A known driver ID must agree with a car-number match.
            if 'driverId_ref' in candidates:
                candidates = candidates.loc[
                    candidates['driverId'].isna() | candidates['driverId'].eq(candidates['driverId_ref'])
                ]
            for column in id_columns:
                if column not in key:
                    qualifying[column] = qualifying[column].fillna(candidates[f'{column}_ref'].astype('string'))
            missing_ids = qualifying[id_columns].isna().any(axis=1)

if missing_ids.any():
    unresolved = qualifying.loc[missing_ids, ['Year', 'Round', 'DriverNumber', *id_columns]]
    raise ValueError(
        f"Missing driver or constructor IDs for {len(unresolved)} qualifying rows. "
        "The qualifying export was left untouched.\n"
        f"{unresolved.head(20).to_string(index=False)}"
    )

qualifying_with_driverId = pd.merge(
    qualifying,
    active_drivers,
    on='driverId',
    # left_on='Abbreviation', 
    # right_on='abbreviation',
    how='left',
    suffixes=('', '_drivers')
).drop_duplicates(subset=['Year', 'Round', 'DriverNumber'])

# print(qualifying_with_driverId.columns.to_list())
# qualifying_with_driverId['driverId'] = qualifying_with_driverId['driverId'].replace({'jos-verstappen': 'max-verstappen'})

qualifying_with_driverId = pd.merge(
    qualifying_with_driverId,
    constructors[['id', 'name']],
    left_on='constructorId',
    right_on='id',
    how='left',
    suffixes=('', '_constructor')
).drop_duplicates(subset=['Year', 'Round', 'DriverNumber'])

# Also, if there are duplicate columns in general, keep only the first occurrence of each
_, idx = np.unique(qualifying_with_driverId.columns, return_index=True)
qualifying_with_driverId = qualifying_with_driverId.iloc[:, idx]


# Compute best times from whichever qualifying segments are available.
split_columns = ['q1_sec', 'q2_sec', 'q3_sec']
split_times = qualifying_with_driverId.reindex(columns=split_columns).apply(pd.to_numeric, errors='coerce')
qualifying_with_driverId[split_columns] = split_times
best_qual_time = split_times.min(axis=1)
if 'best_qual_time' in qualifying_with_driverId:
    # Older exports can have a best time even where all three split times are missing.
    best_qual_time = best_qual_time.fillna(qualifying_with_driverId['best_qual_time'])
qualifying_with_driverId['best_qual_time'] = best_qual_time

# Fill constructorName from constructors mapping when missing
ctor_map = constructors.set_index('id')['name'].to_dict()
if 'constructorName' in qualifying_with_driverId.columns:
    qualifying_with_driverId['constructorName'] = qualifying_with_driverId['constructorName'].fillna(qualifying_with_driverId['constructorId'].map(ctor_map))
else:
    qualifying_with_driverId['constructorName'] = qualifying_with_driverId['constructorId'].map(ctor_map)

# Group teammates by constructor ID, falling back to the constructor name.
qualifying_with_driverId['constructor_group'] = qualifying_with_driverId['constructorId'].fillna(qualifying_with_driverId.get('constructorName'))
qualifying_with_driverId = add_teammate_delta(
    qualifying_with_driverId,
    ['Year', 'Round', 'constructor_group'],
    'best_qual_time',
    'teammate_qual_delta'
)

# Calculate position (rank) for Q1, Q2, Q3 times (lower time = better rank)
# Ensure numeric seconds columns
for _c in ['q1_sec', 'q2_sec', 'q3_sec']:
    if _c in qualifying_with_driverId.columns:
        # Handle possible duplicate column names (which yield a DataFrame slice)
        col = qualifying_with_driverId.loc[:, _c]
        if isinstance(col, pd.DataFrame):
            col = col.iloc[:, 0]
        qualifying_with_driverId[_c] = pd.to_numeric(col, errors='coerce')

for q in ['q1_sec', 'q2_sec', 'q3_sec']:
    if q in qualifying_with_driverId.columns:
        pos_col = q.lower().replace('_sec', '_pos')
        # Compute per-group ranks robustly even if selecting q yields a DataFrame
        def _rank_for_group(g):
            col = g[q]
            if isinstance(col, pd.DataFrame):
                col = col.iloc[:, 0]
            return col.rank(method='min', ascending=True)

        # Use groupby on the specific column to avoid applying on grouping columns
        # This prevents the FutureWarning about DataFrameGroupBy.apply operating on grouping cols.
        try:
            # Use transform to compute per-group ranks without invoking GroupBy.apply on the
            # grouping columns. transform returns a Series aligned to the original index.
            ranked = qualifying_with_driverId.groupby(['Year', 'Round'])[q].transform(lambda s: s.rank(method='min', ascending=True))
            qualifying_with_driverId[pos_col] = ranked
        except Exception:
            # Fallback: use groupby.apply on the full DataFrame but explicitly request
            # include_groups=False to avoid the FutureWarning about grouping columns.
            ranked = qualifying_with_driverId.groupby(['Year', 'Round']).apply(_rank_for_group, include_groups=False)
            if isinstance(ranked, pd.DataFrame):
                ranked = ranked.iloc[:, 0]
            ranked = ranked.reset_index(level=[0, 1], drop=True)
            qualifying_with_driverId[pos_col] = ranked

# Optionally, rename for consistency with your output columns
qualifying_with_driverId.rename(columns={
    # 'Q1_sec': 'q1_sec', 'Q2_sec': 'q2_sec', 'Q3_sec': 'q3_sec',
    'Q1_pos': 'q1_pos', 'Q2_pos': 'q2_pos', 'Q3_pos': 'q3_pos'
}, inplace=True)

# qualifying_with_driverId.rename(columns={'Q1_sec': 'q1_sec', 'Q2_sec': 'q2_sec', 'Q3_sec': 'q3_sec'}, inplace=True)

# Ensure expected output columns exist so exports remain stable across runs
expected_columns = [
    'Year', 'Round', 'Event', 'raceId', 'DriverNumber', 'Abbreviation', 'FullName',
    'LastName', 'driverId', 'constructorName', 'q1_sec', 'q1_pos', 'q2_sec', 'q2_pos', 'q3_sec', 'q3_pos',
    'best_qual_time', 'teammate_qual_delta',
    # Lap-level granular metrics (2018+ from FastF1)
    'total_qualifying_laps', 'valid_laps', 'deleted_laps',
    'best_sector1_sec', 'best_sector2_sec', 'best_sector3_sec',
    'theoretical_best_lap', 'actual_best_lap', 'theoretical_gap',
    'lap_time_std', 'sector1_std', 'sector2_std', 'sector3_std',
    'avg_sector1_sec', 'avg_sector2_sec', 'avg_sector3_sec', 'primary_compound',
    # Driver career stats
    'totalChampionshipPoints', 'totalChampionshipWins', 'totalFastestLaps', 'totalGrandSlams', 'totalPodiums',
    'totalPoints', 'totalPolePositions', 'totalRaceEntries', 'totalRaceLaps',
    'totalRaceStarts', 'totalRaceWins', 'bestChampionshipPosition', 'bestRaceResult', 'bestStartingGridPosition',
    'constructorId',
]

for col in expected_columns:
    if col not in qualifying_with_driverId.columns:
        qualifying_with_driverId[col] = pd.NA

# Replace the export only after validation and a complete write.
with NamedTemporaryFile(dir=DATA_DIR, delete=False) as output:
    pending_path = output.name
try:
    qualifying_with_driverId.to_csv(pending_path, sep='\t', index=False, columns=expected_columns)
    os.replace(pending_path, csv_path)
finally:
    if path.exists(pending_path):
        os.unlink(pending_path)

print(f"Saved qualifying results, including {len(qualifying_results_list)} new sessions.")
if rate_limit_hit:
    print("Rate limit reached. Run again to continue fetching qualifying data.")
