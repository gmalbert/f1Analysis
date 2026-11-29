import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest


@pytest.mark.parametrize('matching_driver', ['known-driver', 'different-driver'])
def test_refresh_with_no_new_sessions_preserves_existing_qualifying_data(tmp_path, monkeypatch, matching_driver):
    script = Path(__file__).resolve().parents[1] / 'fastF1-qualifying.py'
    data = tmp_path / 'data_files'
    data.mkdir()
    (data / 'f1db-drivers.json').write_text('[{"id": "known-driver"}]')
    (data / 'f1db-constructors.json').write_text('[{"id": "team-a", "name": "Team A"}]')
    (data / 'f1db-races.json').write_text('[{"id": 1, "year": 2025, "round": 1}]')
    pd.DataFrame([{'raceId': 1, 'driverId': matching_driver, 'constructorId': 'team-a'}]).to_json(
        data / 'f1db-races-race-results.json', orient='records'
    )
    (data / 'active_drivers.csv').write_text('driverId\nabbreviation-only\n')
    csv = data / 'all_qualifying_races.csv'
    csv.write_text(
        'Year\tRound\tDriverNumber\tdriverId\tconstructorId\tq1_sec\tq2_sec\tq3_sec\tbest_qual_time\tteammate_qual_delta\n'
        '2025\t1\t11\tknown-driver\t\t\t\t\t81.25\t-0.5\n'
        '2025\t1\t22\tother-driver\tteam-a\t83.0\t82.0\t\t84.0\t0.5\n'
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, 'fastf1', SimpleNamespace(Cache=SimpleNamespace(enable_cache=lambda _: None)))
    monkeypatch.setitem(sys.modules, 'fastf1.ergast', SimpleNamespace(
        Ergast=lambda **_: SimpleNamespace(get_race_schedule=lambda **_: pd.DataFrame()),
    ))
    monkeypatch.setitem(sys.modules, 'fastf1.req', SimpleNamespace(RateLimitExceededError=RuntimeError))

    runpy.run_path(str(script), run_name='__main__')

    result = pd.read_csv(csv, sep='\t').set_index('DriverNumber')
    assert result['best_qual_time'].to_dict() == {11: 81.25, 22: 82.0}
    assert result.at[22, 'constructorId'] == 'team-a'
    if matching_driver == 'known-driver':
        assert result.at[11, 'constructorId'] == 'team-a'
        assert result.at[11, 'constructorName'] == 'Team A'
        assert result['teammate_qual_delta'].to_dict() == {11: -0.75, 22: 0.75}
    else:
        assert pd.isna(result.at[11, 'constructorId'])
        assert result['teammate_qual_delta'].to_dict() == {11: -0.5, 22: 0.5}
