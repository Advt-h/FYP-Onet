"""initial schema

Baseline captured from the schema as it stood before Alembic existed -- the
combined result of Base.metadata.create_all() plus the seven hand-written
ALTER TABLE blocks that used to live in app/db/init_db.py. Verified against
the live development database at the time of writing: zero drift, every table
and column identical, which is why an existing database can simply be stamped
at this revision rather than migrated to it.

Nothing before this point is reconstructable, and nothing needs to be: this
is where the schema's recorded history starts.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-09-13
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0001_initial_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table('users',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('email', sa.String(), nullable=False),
    sa.Column('hashed_password', sa.String(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('(CURRENT_TIMESTAMP)'), nullable=False),
    sa.PrimaryKeyConstraint('id')
    )
    with op.batch_alter_table('users', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_users_email'), ['email'], unique=True)
        batch_op.create_index(batch_op.f('ix_users_id'), ['id'], unique=False)

    op.create_table('recommendation_history',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('user_id', sa.Integer(), nullable=False),
    sa.Column('recommended_role', sa.String(), nullable=False),
    sa.Column('match_score', sa.Float(), nullable=True),
    sa.Column('missing_skills', sa.JSON(), nullable=True),
    sa.Column('recommended_courses', sa.JSON(), nullable=True),
    sa.Column('recommended_projects', sa.JSON(), nullable=True),
    sa.Column('recommended_certifications', sa.JSON(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('(CURRENT_TIMESTAMP)'), nullable=False),
    sa.ForeignKeyConstraint(['user_id'], ['users.id'], ),
    sa.PrimaryKeyConstraint('id')
    )
    with op.batch_alter_table('recommendation_history', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_recommendation_history_id'), ['id'], unique=False)
        batch_op.create_index(batch_op.f('ix_recommendation_history_user_id'), ['user_id'], unique=False)

    op.create_table('user_metadata',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('user_id', sa.Integer(), nullable=False),
    sa.Column('name', sa.String(), nullable=True),
    sa.Column('education', sa.String(), nullable=True),
    sa.Column('experience_years', sa.Float(), nullable=True),
    sa.Column('career_goal', sa.Text(), nullable=True),
    sa.Column('preferred_roles', sa.String(), nullable=True),
    sa.Column('preferred_location', sa.String(), nullable=True),
    sa.Column('github_username', sa.String(), nullable=True),
    sa.Column('resume_hash', sa.String(), nullable=True),
    sa.Column('extracted_skills', sa.JSON(), nullable=True),
    sa.Column('skills_extracted_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('extractor_version', sa.Integer(), nullable=True),
    sa.Column('extracted_certifications', sa.JSON(), nullable=True),
    sa.Column('extracted_education', sa.JSON(), nullable=True),
    sa.Column('extracted_github_skills', sa.JSON(), nullable=True),
    sa.Column('github_data_fetched_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('github_fetch_status', sa.String(), nullable=True),
    sa.Column('ott_results', sa.JSON(), nullable=True),
    sa.Column('ott_computed_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('ott_reg', sa.Float(), nullable=True),
    sa.Column('ott_tau', sa.Float(), nullable=True),
    sa.Column('ott_num_iters', sa.Integer(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('(CURRENT_TIMESTAMP)'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('(CURRENT_TIMESTAMP)'), nullable=False),
    sa.ForeignKeyConstraint(['user_id'], ['users.id'], ),
    sa.PrimaryKeyConstraint('id')
    )
    with op.batch_alter_table('user_metadata', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_user_metadata_id'), ['id'], unique=False)
        batch_op.create_index(batch_op.f('ix_user_metadata_user_id'), ['user_id'], unique=True)

    op.create_table('user_profile_memories',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('user_id', sa.Integer(), nullable=False),
    sa.Column('memory_type', sa.String(), nullable=False),
    sa.Column('content', sa.Text(), nullable=False),
    sa.Column('source', sa.String(), nullable=True),
    sa.Column('metadata_json', sa.JSON(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('(CURRENT_TIMESTAMP)'), nullable=False),
    sa.ForeignKeyConstraint(['user_id'], ['users.id'], ),
    sa.PrimaryKeyConstraint('id')
    )
    with op.batch_alter_table('user_profile_memories', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_user_profile_memories_id'), ['id'], unique=False)
        batch_op.create_index(batch_op.f('ix_user_profile_memories_memory_type'), ['memory_type'], unique=False)
        batch_op.create_index(batch_op.f('ix_user_profile_memories_user_id'), ['user_id'], unique=False)

    op.create_table('user_profiles',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('user_id', sa.Integer(), nullable=False),
    sa.Column('name', sa.String(), nullable=False),
    sa.Column('education', sa.String(), nullable=True),
    sa.Column('experience_years', sa.Float(), nullable=True),
    sa.Column('career_goal', sa.Text(), nullable=True),
    sa.Column('preferred_roles', sa.JSON(), nullable=True),
    sa.Column('preferred_location', sa.String(), nullable=True),
    sa.Column('github_username', sa.String(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('(CURRENT_TIMESTAMP)'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('(CURRENT_TIMESTAMP)'), nullable=False),
    sa.ForeignKeyConstraint(['user_id'], ['users.id'], ),
    sa.PrimaryKeyConstraint('id')
    )
    with op.batch_alter_table('user_profiles', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_user_profiles_id'), ['id'], unique=False)
        batch_op.create_index(batch_op.f('ix_user_profiles_user_id'), ['user_id'], unique=True)

    op.create_table('user_projects',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('user_id', sa.Integer(), nullable=False),
    sa.Column('project_title', sa.String(), nullable=False),
    sa.Column('description', sa.Text(), nullable=True),
    sa.Column('skills_used', sa.JSON(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('(CURRENT_TIMESTAMP)'), nullable=False),
    sa.ForeignKeyConstraint(['user_id'], ['users.id'], ),
    sa.PrimaryKeyConstraint('id')
    )
    with op.batch_alter_table('user_projects', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_user_projects_id'), ['id'], unique=False)
        batch_op.create_index(batch_op.f('ix_user_projects_user_id'), ['user_id'], unique=False)

    op.create_table('user_skills',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('user_id', sa.Integer(), nullable=False),
    sa.Column('skill_name', sa.String(), nullable=False),
    sa.Column('source', sa.String(), nullable=True),
    sa.Column('confidence', sa.Float(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('(CURRENT_TIMESTAMP)'), nullable=False),
    sa.ForeignKeyConstraint(['user_id'], ['users.id'], ),
    sa.PrimaryKeyConstraint('id')
    )
    with op.batch_alter_table('user_skills', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_user_skills_id'), ['id'], unique=False)
        batch_op.create_index(batch_op.f('ix_user_skills_skill_name'), ['skill_name'], unique=False)
        batch_op.create_index(batch_op.f('ix_user_skills_user_id'), ['user_id'], unique=False)



def downgrade() -> None:
    with op.batch_alter_table('user_skills', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_user_skills_user_id'))
        batch_op.drop_index(batch_op.f('ix_user_skills_skill_name'))
        batch_op.drop_index(batch_op.f('ix_user_skills_id'))

    op.drop_table('user_skills')
    with op.batch_alter_table('user_projects', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_user_projects_user_id'))
        batch_op.drop_index(batch_op.f('ix_user_projects_id'))

    op.drop_table('user_projects')
    with op.batch_alter_table('user_profiles', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_user_profiles_user_id'))
        batch_op.drop_index(batch_op.f('ix_user_profiles_id'))

    op.drop_table('user_profiles')
    with op.batch_alter_table('user_profile_memories', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_user_profile_memories_user_id'))
        batch_op.drop_index(batch_op.f('ix_user_profile_memories_memory_type'))
        batch_op.drop_index(batch_op.f('ix_user_profile_memories_id'))

    op.drop_table('user_profile_memories')
    with op.batch_alter_table('user_metadata', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_user_metadata_user_id'))
        batch_op.drop_index(batch_op.f('ix_user_metadata_id'))

    op.drop_table('user_metadata')
    with op.batch_alter_table('recommendation_history', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_recommendation_history_user_id'))
        batch_op.drop_index(batch_op.f('ix_recommendation_history_id'))

    op.drop_table('recommendation_history')
    with op.batch_alter_table('users', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_users_id'))
        batch_op.drop_index(batch_op.f('ix_users_email'))

    op.drop_table('users')
