-- Compatibility migration for the existing deployed WhatIsMySOP D1 database.
-- Additive only: preserves existing workspaces, users, SOP versions and logs.
ALTER TABLE workspaces ADD COLUMN name_normalized TEXT;
ALTER TABLE workspaces ADD COLUMN status TEXT NOT NULL DEFAULT 'ACTIVE';
UPDATE workspaces SET name_normalized=lower(trim(name)) WHERE name_normalized IS NULL;
CREATE UNIQUE INDEX IF NOT EXISTS idx_workspaces_name_normalized ON workspaces(name_normalized);
ALTER TABLE users ADD COLUMN username TEXT;
ALTER TABLE users ADD COLUMN full_name TEXT;
ALTER TABLE users ADD COLUMN status TEXT NOT NULL DEFAULT 'ACTIVE';
ALTER TABLE users ADD COLUMN preferred_theme TEXT NOT NULL DEFAULT 'light';
ALTER TABLE users ADD COLUMN preferred_language TEXT NOT NULL DEFAULT 'en';
UPDATE users SET username=lower(substr(email,1,instr(email,'@')-1)) WHERE username IS NULL;
UPDATE users SET full_name=coalesce(nullif(name,''),email) WHERE full_name IS NULL;
CREATE UNIQUE INDEX IF NOT EXISTS idx_users_workspace_username ON users(workspace_id,username);
ALTER TABLE departments ADD COLUMN description TEXT;
ALTER TABLE documents ADD COLUMN object_key TEXT;
ALTER TABLE documents ADD COLUMN original_name TEXT;
ALTER TABLE documents ADD COLUMN mime_type TEXT;
ALTER TABLE documents ADD COLUMN size_bytes INTEGER NOT NULL DEFAULT 0;
ALTER TABLE documents ADD COLUMN language_code TEXT;
ALTER TABLE documents ADD COLUMN indexing_status TEXT NOT NULL DEFAULT 'INDEXED';
ALTER TABLE documents ADD COLUMN uploaded_by TEXT;
UPDATE documents SET original_name=filename WHERE original_name IS NULL;
UPDATE documents SET mime_type=content_type WHERE mime_type IS NULL;
UPDATE documents SET indexing_status=CASE WHEN lower(status) IN ('indexed','approved','active') THEN 'INDEXED' ELSE 'QUEUED' END;
CREATE TABLE IF NOT EXISTS workspace_admins (
 id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, full_name TEXT NOT NULL,
 email TEXT NOT NULL UNIQUE, password_hash TEXT NOT NULL,
 status TEXT NOT NULL DEFAULT 'ACTIVE', created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
 FOREIGN KEY(workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS user_departments (
 user_id TEXT NOT NULL, department_id TEXT NOT NULL, PRIMARY KEY(user_id,department_id),
 FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
 FOREIGN KEY(department_id) REFERENCES departments(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS document_departments (
 document_id TEXT NOT NULL, department_id TEXT NOT NULL, PRIMARY KEY(document_id,department_id),
 FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE,
 FOREIGN KEY(department_id) REFERENCES departments(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS user_document_permissions (
 user_id TEXT NOT NULL, document_id TEXT NOT NULL, granted_by TEXT NOT NULL,
 created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(user_id,document_id),
 FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
 FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS document_chunks (
 id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, document_id TEXT NOT NULL,
 topic_id TEXT, page_number INTEGER, chunk_number INTEGER NOT NULL,
 content TEXT NOT NULL, language_code TEXT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
 FOREIGN KEY(workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE,
 FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_document_chunks_workspace ON document_chunks(workspace_id,document_id);
CREATE TABLE IF NOT EXISTS wmisop_sessions (
 id TEXT PRIMARY KEY, user_id TEXT NOT NULL, workspace_id TEXT NOT NULL,
 role TEXT NOT NULL, expires_at TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
 FOREIGN KEY(workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_wmisop_sessions_expiry ON wmisop_sessions(expires_at);
CREATE TABLE IF NOT EXISTS platform_admin_sessions (
 id TEXT PRIMARY KEY, token_hash TEXT NOT NULL UNIQUE, expires_at TEXT NOT NULL,
 created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS audit_events (
 id TEXT PRIMARY KEY, workspace_id TEXT, actor_id TEXT, actor_role TEXT NOT NULL,
 action TEXT NOT NULL, target_type TEXT, target_id TEXT,
 details_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS chat_history (
 id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, user_id TEXT,
 question TEXT NOT NULL, answer TEXT NOT NULL, language_code TEXT,
 created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
