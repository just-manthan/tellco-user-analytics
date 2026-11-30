import pytest

from tellco import cleaning, engagement, experience
from tellco.data import generate_synthetic_xdr


@pytest.fixture(scope="session")
def raw_df():
    return generate_synthetic_xdr(n_sessions=1500, n_users=400, random_state=7)


@pytest.fixture(scope="session")
def clean_df(raw_df):
    return cleaning.clean_xdr(raw_df)


@pytest.fixture(scope="session")
def eng_result(clean_df):
    return engagement.cluster_engagement(engagement.aggregate_engagement(clean_df), k=3)


@pytest.fixture(scope="session")
def exp_result(clean_df):
    return experience.cluster_experience(experience.aggregate_experience(clean_df), k=3)
