"""Public catalogue contract replaces the restricted historical course catalogue."""
import pytest
from app.business.insurance_course_catalog import query_course_candidates, course_product

def test_synthetic_catalogue_has_no_commercial_prices():
    rows=query_course_candidates({})['products']
    assert len(rows)==2
    assert all(r['premiumFrom'] is None and not r['quoteAvailable'] for r in rows)
    assert query_course_candidates({'premium_min':5000})['products']==[]

def test_catalogue_rejects_unregistered_fields_and_historical_products():
    with pytest.raises(ValueError): query_course_candidates({'ownerId':2})
    with pytest.raises(ValueError): query_course_candidates({'limit':True})
    assert course_product('COURSE-001') is None
