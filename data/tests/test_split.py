import uuid

from split import BUCKETS, VAL_BUCKETS, bucket, is_val


def make_ids(n: int) -> list[str]:
    return [f"<urn:uuid:{uuid.UUID(int=i * 0x9E3779B97F4A7C15)}>" for i in range(n)]


def test_deterministic():
    ids = make_ids(1000)
    assert [is_val(i) for i in ids] == [is_val(i) for i in ids]
    assert bucket("<urn:uuid:abc>") == bucket("<urn:uuid:abc>")


def test_known_value_is_stable_across_runs():
    # Pins the hash so a change of split rule shows up as a test failure.
    assert bucket("<urn:uuid:00000000-0000-0000-0000-000000000000>") == 8134


def test_share_is_about_one_percent():
    ids = make_ids(200_000)
    share = sum(is_val(i) for i in ids) / len(ids)
    assert 0.008 < share < 0.012, share


def test_partition_is_disjoint_and_complete():
    ids = make_ids(20_000)
    val = {i for i in ids if is_val(i)}
    train = {i for i in ids if not is_val(i)}
    assert val.isdisjoint(train)
    assert len(val) + len(train) == len(set(ids))


def test_bucket_range():
    assert all(0 <= bucket(i) < BUCKETS for i in make_ids(1000))
    assert VAL_BUCKETS / BUCKETS == 0.01
