
from unittest.mock import Mock

import pytest
import requests

from providers.sec_provider import (
    SECProvider,
    SECProviderError,
    SECCompanyNotFoundError,
)


@pytest.fixture
def mock_session():
    return Mock(spec=requests.Session)


@pytest.fixture
def sec_provider(mock_session):
    return SECProvider(
        user_agent="TestResearchApp/1.0 test@example.com",
        session=mock_session,
    )


def test_get_company_cik(sec_provider, mock_session):
    response = Mock()

    response.json.return_value = {
        "0": {
            "cik_str": 320193,
            "ticker": "AAPL",
            "title": "Apple Inc.",
        },
        "1": {
            "cik_str": 789019,
            "ticker": "MSFT",
            "title": "Microsoft Corporation",
        },
    }

    mock_session.get.return_value = response

    cik = sec_provider.get_company_cik("aapl")

    assert cik == "0000320193"

    mock_session.get.assert_called_once()


def test_ticker_mapping_is_cached(sec_provider, mock_session):
    response = Mock()

    response.json.return_value = {
        "0": {
            "cik_str": 320193,
            "ticker": "AAPL",
            "title": "Apple Inc.",
        }
    }

    mock_session.get.return_value = response

    sec_provider.get_company_cik("AAPL")
    sec_provider.get_company_cik("AAPL")

    assert mock_session.get.call_count == 1


def test_unknown_ticker_raises_error(sec_provider, mock_session):
    response = Mock()

    response.json.return_value = {
        "0": {
            "cik_str": 320193,
            "ticker": "AAPL",
            "title": "Apple Inc.",
        }
    }

    mock_session.get.return_value = response

    with pytest.raises(SECCompanyNotFoundError):
        sec_provider.get_company_cik("UNKNOWN")


def test_get_company_facts(sec_provider, mock_session):
    mapping_response = Mock()

    mapping_response.json.return_value = {
        "0": {
            "cik_str": 320193,
            "ticker": "AAPL",
            "title": "Apple Inc.",
        }
    }

    facts_response = Mock()

    facts_response.json.return_value = {
        "cik": 320193,
        "entityName": "Apple Inc.",
        "facts": {
            "us-gaap": {
                "Revenues": {}
            }
        },
    }

    mock_session.get.side_effect = [
        mapping_response,
        facts_response,
    ]

    result = sec_provider.get_company_facts("AAPL")

    assert result["entityName"] == "Apple Inc."
    assert "us-gaap" in result["facts"]

    assert mock_session.get.call_count == 2


def test_http_failure_is_wrapped(sec_provider, mock_session):
    mock_session.get.side_effect = requests.Timeout(
        "Connection timed out"
    )

    with pytest.raises(SECProviderError):
        sec_provider.get_company_cik("AAPL")


def test_user_agent_is_required():
    with pytest.raises(ValueError):
        SECProvider(user_agent="")

def test_host_header_is_not_hardcoded():
    provider = SECProvider(
        user_agent="TestResearchApp/1.0 test@example.com"
    )

    assert "Host" not in provider.headers