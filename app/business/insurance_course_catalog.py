"""Compatibility boundary for the public, synthetic product catalogue.

This module is a new implementation. It does not load the unlicensed course
models, repositories, seed rows or product service. No premiums are invented.
"""
import json
from pathlib import Path

CONTRACT = Path(__file__).resolve().parents[2] / 'data/insurance/shared-contract.json'
CATEGORIES = ('medical', 'critical_illness', 'life', 'accident')
NOTICE = '开源构造教学产品，仅解释示例规则，不是可购买产品或个人报价。'


def initialize_course_catalog():
    return None


def query_course_candidates(args, user=None):
    allowed = {'categories', 'category', 'premium_min', 'limit', 'limit_per_category'}
    if not isinstance(args, dict) or set(args) - allowed:
        raise ValueError('Unknown catalogue parameters')
    if 'category' in args and 'categories' in args:
        raise ValueError('Choose category or categories')
    categories = args.get('categories', [args['category']] if 'category' in args else list(CATEGORIES))
    if not isinstance(categories, list) or not 1 <= len(categories) <= 4 or any(c not in CATEGORIES for c in categories):
        raise ValueError('Unknown insurance category')
    limit = args.get('limit_per_category', args.get('limit', 5))
    if type(limit) is not int or not 1 <= limit <= 5:
        raise ValueError('Limit must be between 1 and 5')
    threshold = args.get('premium_min')
    if threshold is not None:
        import math
        if type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 <= threshold <= 100000000:
            raise ValueError('Invalid price threshold')
    products = []
    counts = {}
    for index, row in enumerate(json.loads(CONTRACT.read_text(encoding='utf-8'))['products'], 1):
        category = row['category']
        if category not in categories or threshold is not None or counts.get(category, 0) >= limit:
            continue
        counts[category] = counts.get(category, 0) + 1
        products.append({
            'id': index, 'productId': row['productId'], 'name': row['name'],
            'category': category, 'versions': [v['version'] for v in row['versions']],
            'insurer': '构造教学产品', 'description': NOTICE, 'clauseName': row['productId'],
            'premiumFrom': None, 'premiumTo': None, 'targetGroup': '未评估个人适用性',
            'highlights': [], 'quoteAvailable': False, 'sourceKind': 'teaching',
            'priceNotice': NOTICE, 'sourceRef': 'data/insurance/shared-contract.json',
        })
    return {'products': products, 'notice': NOTICE, 'source': 'public-synthetic-catalogue',
            'query': {'categories': categories, 'limit_per_category': limit, 'premium_min': threshold}}


def list_course_products():
    return query_course_candidates({})['products']


def course_product(product_id):
    # Synthetic products are resolved by the existing contract lookup first.
    # Historical course-only identifiers intentionally do not resolve publicly.
    return None
