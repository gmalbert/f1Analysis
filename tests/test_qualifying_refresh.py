import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest


@pytest.mark.parametrize('source', ['fastf1', 'qualifying', 'race', 'unresolved'])
def test_refresh_with_no_new_sessions_preserves_existing_qualifying_data(tmp_path, monkeypatch, source):
    script = Path(__file__).resolve().parents[1] / 'fastF1-qualifying.py'
    data = tmp_path / 'data_files'
    data.mkdir()
    (data / 'f1db-drivers.json').write_text('[{"id": "known-driver"}]')
    (data / 'f1db-constructors.json').write_text('[{"id": "team-a", "name": "Team A"}]')
    (data / 'f1db-races.json').write_text('[{"id": 1, "year": 2025, "round": 1}]')
    for kind in ('qualifying', 'race'):
        driver_id = 'known-driver' if source == kind else 'different-driver'
        number = 11 if source in (kind, 'unresolved') else 99
        pd.DataFrame([{'raceId': 1, 'driverNumber': number, 'driverId': driver_id, 'constructorId': 'team-a'}]).to_json(
            data / f'f1db-races-{kind}-results.json', orient='records'
        )
    (data / 'active_drivers.csv').write_text('driverId\nabbreviation-only\n')
    csv = data / 'all_qualifying_races.csv'
    incoming = 'known-driver\tteam-a\t83.0' if source == 'fastf1' else '\t\t'
    driver_id = 'known-driver' if source == 'unresolved' else ''
    csv.write_text(
        'Year\tRound\tDriverNumber\tdriverId\tconstructorId\tq1_sec\tq2_sec\tq3_sec\tbest_qual_time\tDriverId\tTeamId\tQ1_sec\n'
        f'2025\t1\t11\t{driver_id}\t  \t\t\t\t81.25\t{incoming}\n'
        '2025\t1\t22\tother-driver\tteam-a\t83.0\t82.0\t\t84.0\tignored-driver\tignored-team\t90.0\n'
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, 'fastf1', SimpleNamespace(Cache=SimpleNamespace(enable_cache=lambda _: None)))
    monkeypatch.setitem(sys.modules, 'fastf1.ergast', SimpleNamespace(
        Ergast=lambda **_: SimpleNamespace(get_race_schedule=lambda **_: pd.DataFrame()),
    ))
    monkeypatch.setitem(sys.modules, 'fastf1.req', SimpleNamespace(RateLimitExceededError=RuntimeError))

    if source == 'unresolved':
        original = csv.read_bytes()
        with pytest.raises(ValueError, match='Missing driver or constructor IDs for 1 qualifying rows'):
            runpy.run_path(str(script), run_name='__main__')
        assert csv.read_bytes() == original
        return

    runpy.run_path(str(script), run_name='__main__')

    result = pd.read_csv(csv, sep='\t').set_index('DriverNumber')
    best_time = 83.0 if source == 'fastf1' else 81.25
    assert result['best_qual_time'].to_dict() == {11: best_time, 22: 82.0}
    assert result['driverId'].to_dict() == {11: 'known-driver', 22: 'other-driver'}
    assert result['constructorId'].to_dict() == {11: 'team-a', 22: 'team-a'}
    assert result.at[11, 'constructorName'] == 'Team A'
    assert result['teammate_qual_delta'].to_dict() == {11: best_time - 82.0, 22: 82.0 - best_time}
