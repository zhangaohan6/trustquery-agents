"""Conservative DuckDB SELECT policy; the database is also opened read-only.

AST validation limits the analytics surface. It is not a proof that a query
answers the user's question, and candidate agreement is not semantic truth.
"""
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope

MAX_ROWS = 100
SAFE_FUNCTIONS = {
    # SQLGlot represents these SQL predicates as Func subclasses too.
    'AND', 'OR', 'EXISTS',
    'COUNT', 'SUM', 'AVG', 'MIN', 'MAX', 'ROUND', 'ABS', 'COALESCE', 'NULLIF',
    'CAST', 'TRY_CAST', 'YEAR', 'MONTH', 'DAY', 'DATE_TRUNC', 'EXTRACT',
    'LOWER', 'UPPER', 'TRIM', 'LENGTH', 'SUBSTRING', 'CONCAT', 'CONCAT_WS',
    'GREATEST', 'LEAST', 'IF', 'CASE', 'ROW_NUMBER', 'RANK', 'DENSE_RANK',
}


def validate(sql, tables):
    if not isinstance(sql, str) or not 1 <= len(sql.strip()) <= 16000:
        return False, 'invalid_sql_length'
    if sql.strip().upper() == 'UNANSWERABLE':
        return False, 'unanswerable'
    try:
        statements = [s for s in sqlglot.parse(sql, read='duckdb') if s is not None]
        if len(statements) != 1:
            return False, 'multiple_statements'
        tree = statements[0]
        if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
            return False, 'not_a_select'
        for node in tree.walk():
            if isinstance(node, (exp.DML, exp.DDL, exp.Command, exp.Into, exp.Lock, exp.Parameter, exp.Placeholder)):
                return False, 'forbidden_statement'
            if isinstance(node, exp.With) and node.args.get('recursive'):
                return False, 'recursive_query_disabled'
            if isinstance(node, exp.Func) and node.sql_name() not in SAFE_FUNCTIONS:
                return False, 'function_not_allowed'
        real_tables = set()
        for scope in traverse_scope(tree):
            for _, source in scope.selected_sources.values():
                if isinstance(source, exp.Table):
                    if not isinstance(source.this, exp.Identifier) or source.catalog or source.db not in ('', 'main'):
                        return False, 'external_source_disabled'
                    name = source.name.lower()
                    if name not in tables:
                        return False, 'table_not_allowed'
                    real_tables.add(name)
        if not real_tables:
            return False, 'no_table_reference'
        # No constant-only answer, including "SELECT 424242 FROM companies".
        for select in tree.selects:
            if not (isinstance(select, (exp.Column, exp.Star)) or select.find(exp.Column, exp.Count, exp.Star)):
                return False, 'ungrounded_projection'
        # Fetch one extra row to detect truncation rather than claiming a partial
        # result is complete. A model-supplied smaller LIMIT remains intact.
        limit = tree.args.get('limit')
        if limit is not None:
            value = limit.expression
            if not isinstance(value, exp.Literal) or not value.is_int or not 0 <= int(value.this) <= 10000:
                return False, 'invalid_limit'
            cap = min(int(value.this), MAX_ROWS + 1)
        else:
            cap = MAX_ROWS + 1
        return True, tree.limit(cap).sql(dialect='duckdb')
    except (sqlglot.errors.SqlglotError, ValueError, TypeError, AttributeError):
        return False, 'sql_parse_failed'
