"""SQLAlchemy ORM models mirroring db/schema.sql."""

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Column,
    Computed,
    DateTime,
    Float,
    ForeignKey,
    Index,
    SmallInteger,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import declarative_base, relationship

# RoBERTa-base pooled/CLS output from the fine-tuned v11 AI-text classifier.
EMBEDDING_DIM = 768

Base = declarative_base()


class Account(Base):
    __tablename__ = "accounts"
    __table_args__ = (
        CheckConstraint("label IS NULL OR label IN (0, 1)", name="chk_accounts_label"),
    )

    id = Column(BigInteger, primary_key=True, autoincrement=False)
    features = Column(JSONB)
    label = Column(SmallInteger)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())


class Edge(Base):
    __tablename__ = "edges"
    __table_args__ = (
        Index("idx_edges_source", "source_id"),
        Index("idx_edges_target", "target_id"),
        Index("idx_edges_type", "edge_type"),
    )

    id = Column(BigInteger, primary_key=True)
    source_id = Column(BigInteger, ForeignKey("accounts.id", ondelete="CASCADE"), nullable=False)
    target_id = Column(BigInteger, ForeignKey("accounts.id", ondelete="CASCADE"), nullable=False)
    edge_type = Column(Text, nullable=False)
    timestamp = Column(DateTime(timezone=True), nullable=False)

    source = relationship("Account", foreign_keys=[source_id], passive_deletes=True)
    target = relationship("Account", foreign_keys=[target_id], passive_deletes=True)


class Tweet(Base):
    __tablename__ = "tweets"
    __table_args__ = (
        Index("idx_tweets_account", "account_id"),
        Index("idx_tweets_timestamp", "timestamp"),
        Index(
            "idx_tweets_content_vector",
            "content_vector",
            postgresql_using="hnsw",
            postgresql_ops={"content_vector": "vector_cosine_ops"},
        ),
    )

    id = Column(BigInteger, primary_key=True, autoincrement=False)
    account_id = Column(BigInteger, ForeignKey("accounts.id", ondelete="CASCADE"), nullable=False)
    text = Column(Text, nullable=False)
    timestamp = Column(DateTime(timezone=True), nullable=False)
    content_vector = Column(Vector(EMBEDDING_DIM), nullable=True)

    account = relationship("Account", passive_deletes=True)


class Conversation(Base):
    __tablename__ = "conversations"
    __table_args__ = (
        CheckConstraint("account_a_id <> account_b_id"),
        Index("idx_conversations_a", "account_a_id"),
        Index("idx_conversations_b", "account_b_id"),
    )

    id = Column(BigInteger, primary_key=True)
    account_a_id = Column(BigInteger, ForeignKey("accounts.id", ondelete="CASCADE"), nullable=False)
    account_b_id = Column(BigInteger, ForeignKey("accounts.id", ondelete="CASCADE"), nullable=False)
    started_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    pair_low = Column(BigInteger, Computed("LEAST(account_a_id, account_b_id)", persisted=True))
    pair_high = Column(BigInteger, Computed("GREATEST(account_a_id, account_b_id)", persisted=True))

    account_a = relationship("Account", foreign_keys=[account_a_id], passive_deletes=True)
    account_b = relationship("Account", foreign_keys=[account_b_id], passive_deletes=True)


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (
        Index("idx_messages_conversation", "conversation_id"),
        Index("idx_messages_sender", "sender_id"),
    )

    id = Column(BigInteger, primary_key=True)
    conversation_id = Column(
        BigInteger, ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False
    )
    sender_id = Column(BigInteger, ForeignKey("accounts.id", ondelete="CASCADE"), nullable=False)
    text = Column(Text, nullable=False)
    timestamp = Column(DateTime(timezone=True), nullable=False)

    conversation = relationship("Conversation", passive_deletes=True)
    sender = relationship("Account", passive_deletes=True)


class Detection(Base):
    __tablename__ = "detections"
    __table_args__ = (
        CheckConstraint(
            "final_verdict IS NULL OR final_verdict IN (0, 1)", name="chk_detections_verdict"
        ),
        Index("idx_detections_account", "account_id"),
        Index("idx_detections_timestamp", "timestamp"),
        Index("idx_detections_conversation", "conversation_id"),
    )

    id = Column(BigInteger, primary_key=True)
    account_id = Column(BigInteger, ForeignKey("accounts.id", ondelete="CASCADE"), nullable=False)
    rgcn_score = Column(Float)
    ai_text_score = Column(Float)
    fusion_score = Column(Float)
    nli_score = Column(Float)
    # SET NULL, not CASCADE: a detection record outlives its source conversation.
    conversation_id = Column(BigInteger, ForeignKey("conversations.id", ondelete="SET NULL"))
    final_verdict = Column(SmallInteger)
    timestamp = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    account = relationship("Account", passive_deletes=True)
    conversation = relationship("Conversation", passive_deletes=True)
