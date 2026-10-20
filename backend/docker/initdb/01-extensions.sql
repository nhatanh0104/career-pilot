-- Runs once when the local volume is first created. Alembic also creates the
-- extension (D2) so Supabase and CI get it the same way.
CREATE EXTENSION IF NOT EXISTS vector;
