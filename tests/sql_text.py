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
