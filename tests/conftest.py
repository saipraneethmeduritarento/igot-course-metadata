"""Shared test helpers and fixtures.

- sql_text: a psycopg2 `sql` object written out as text, without a database connection, so a test
  can check the SQL a module builds. Import it: `from tests.conftest import sql_text`.
- learning_pathway_content: a fixture (ask for it by name as a test argument) holding a content
  API response for a Learning Pathway: milestones -> courses -> child resources.
"""

import copy

import pytest
from psycopg2 import sql


def sql_text(query) -> str:
    """A psycopg2 `sql` object written out as text, without a connection (literals as SQL literals)."""
    if isinstance(query, sql.Composed):
        return "".join(sql_text(part) for part in query.seq)
    if isinstance(query, sql.SQL):
        return query.string
    if isinstance(query, sql.Literal):
        return repr(query.wrapped)
    if isinstance(query, sql.Identifier):
        return ".".join(query.strings)
    return str(query)


# `result.content` of the Extended Content Read API for a Learning Pathway (trimmed to the fields
# the course-structure code reads).
LEARNING_PATHWAY_CONTENT = {
    "identifier": "do_11447541113226035216",
    "courseCategory": "Learning Pathway",
    "milestones_v1": [
        {
            "name": "Milestone 1",
            "courses": [
                {
                    "identifier": "do_114473116981411840113",
                    "name": "Learning Pathway Course one - Testing 26th December",
                    "mimeType": "application/vnd.ekstep.content-collection",
                    "primaryCategory": "Course",
                    "status": "Live",
                    "children": [
                        {
                            "identifier": "do_114473124676968448114",
                            "name": "youtube one",
                            "mimeType": "text/x-url",
                            "index": 1,
                            "depth": 1,
                            "parent": "do_114473116981411840113",
                            "primaryCategory": "Learning Resource",
                            "status": "Live"
                        },
                        {
                            "identifier": "do_114473125568528384115",
                            "name": "Youtube two",
                            "mimeType": "text/x-url",
                            "index": 2,
                            "depth": 1,
                            "parent": "do_114473116981411840113",
                            "primaryCategory": "Learning Resource",
                            "status": "Live"
                        },
                        {
                            "identifier": "do_1144731276433653761102",
                            "name": "Final Assessment",
                            "mimeType": "application/vnd.sunbird.questionset",
                            "index": 3,
                            "depth": 1,
                            "parent": "do_114473116981411840113",
                            "primaryCategory": "Course Assessment",
                            "status": "Review"
                        }
                    ]
                },
                {
                    "identifier": "do_114473130660085760117",
                    "name": "Learning Pathway Course two - Testing 26th December",
                    "mimeType": "application/vnd.ekstep.content-collection",
                    "primaryCategory": "Course",
                    "status": "Live",
                    "children": [
                        {
                            "identifier": "do_114473131090190336118",
                            "name": "Youtube Resource One ",
                            "mimeType": "text/x-url",
                            "index": 1,
                            "depth": 1,
                            "parent": "do_114473130660085760117",
                            "primaryCategory": "Learning Resource",
                            "status": "Live"
                        },
                        {
                            "identifier": "do_114473131468234752119",
                            "name": "Youtube Resource Two",
                            "mimeType": "text/x-url",
                            "index": 2,
                            "depth": 1,
                            "parent": "do_114473130660085760117",
                            "primaryCategory": "Learning Resource",
                            "status": "Live"
                        },
                        {
                            "identifier": "do_1144731316733542401107",
                            "name": "Final Assessment",
                            "mimeType": "application/vnd.sunbird.questionset",
                            "index": 3,
                            "depth": 1,
                            "parent": "do_114473130660085760117",
                            "primaryCategory": "Course Assessment",
                            "status": "Review"
                        }
                    ]
                }
            ]
        }
    ]
}


@pytest.fixture
def learning_pathway_content():
    """A fresh copy of LEARNING_PATHWAY_CONTENT, so a test can change it without affecting others."""
    return copy.deepcopy(LEARNING_PATHWAY_CONTENT)
