import os
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker

# Database configuration (mysql-connector-python with pymysql or mysql-connector fallback)
# We will use pymysql as it avoids some native C-connector compilation issues on Windows,
# but we can fallback to standard mysql+mysqlconnector if needed.
# Since user mentioned: db: youtube, root, 1234
DB_USER = "root"
DB_PASSWORD = "1234"
DB_HOST = "localhost"
DB_PORT = "3306"
DB_NAME = "youtube"

# Try pymysql first (it generally handles the cryptography requirement better on Windows)
DATABASE_URL = f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}?charset=utf8mb4"

engine = create_engine(DATABASE_URL, echo=False)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class ChatHistory(Base):
    __tablename__ = "chat_history"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    video_id = Column(String(50), index=True, nullable=False)
    role = Column(String(20), nullable=False) # 'user' or 'assistant'
    content = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

# Ensure tables are created (will not overwrite existing data)
Base.metadata.create_all(bind=engine)

def get_all_video_ids() -> list[str]:
    """Retrieve a list of all unique video IDs that have chat history, ordered by recent activity."""
    session = SessionLocal()
    try:
        # Get unique video IDs, optionally we could order by max(created_at) but for simplicity we just group by
        records = session.query(ChatHistory.video_id).group_by(ChatHistory.video_id).all()
        return [record[0] for record in records]
    finally:
        session.close()

def get_chat_history(video_id: str) -> list[dict]:
    """Retrieve chat history for a specific video."""
    session = SessionLocal()
    try:
        # Order by created_at ascending
        records = session.query(ChatHistory).filter(ChatHistory.video_id == video_id).order_by(ChatHistory.created_at.asc()).all()
        # Convert to list of dicts suitable for Streamlit
        return [{"role": record.role, "content": record.content} for record in records]
    finally:
        session.close()

def save_chat_message(video_id: str, role: str, content: str):
    """Save a single chat message."""
    session = SessionLocal()
    try:
        new_msg = ChatHistory(video_id=video_id, role=role, content=content)
        session.add(new_msg)
        session.commit()
    except Exception as e:
        session.rollback()
        print(f"[DB Error] Failed to save message: {e}")
    finally:
        session.close()

def clear_chat_history(video_id: str):
    """Delete all history for a specific video."""
    session = SessionLocal()
    try:
        session.query(ChatHistory).filter(ChatHistory.video_id == video_id).delete()
        session.commit()
    except Exception as e:
        session.rollback()
        print(f"[DB Error] Failed to clear history: {e}")
    finally:
        session.close()
