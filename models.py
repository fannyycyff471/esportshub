from sqlalchemy import Column, Integer, String, DateTime, Text, ForeignKey
from sqlalchemy.orm import relationship
from db import Base
from datetime import datetime


class Match(Base):
    __tablename__ = "matches"

    id = Column(Integer, primary_key=True)
    source = Column(String(50), nullable=False)
    source_match_id = Column(String(100), nullable=False, unique=True)
    start_time = Column(String(40), nullable=True)
    league = Column(String(200), nullable=True)
    team_a = Column(String(200), nullable=True)
    team_b = Column(String(200), nullable=True)
    score_a = Column(Integer, nullable=True)
    score_b = Column(Integer, nullable=True)
    winner = Column(String(20), nullable=True)
    status = Column(String(50), nullable=True)
    bo = Column(Integer, nullable=True)
    raw_json = Column(Text, nullable=True)

    games = relationship("MatchGame", back_populates="match", cascade="all, delete-orphan")
    comments = relationship("MatchComment", back_populates="match", cascade="all, delete-orphan")
    reminders = relationship("MatchReminder", back_populates="match", cascade="all, delete-orphan")
    favorites = relationship("MatchFavorite", back_populates="match", cascade="all, delete-orphan")


class MatchGame(Base):
    __tablename__ = "match_games"

    id = Column(Integer, primary_key=True)
    match_id = Column(Integer, ForeignKey("matches.id"), nullable=False)
    game_no = Column(Integer, nullable=True)
    map_name = Column(String(100), nullable=True)
    score_a = Column(Integer, nullable=True)
    score_b = Column(Integer, nullable=True)
    raw_json = Column(Text, nullable=True)

    match = relationship("Match", back_populates="games")


class Team(Base):
    __tablename__ = "teams"

    id = Column(Integer, primary_key=True)
    source_team_id = Column(String(100), nullable=False, unique=True, index=True)
    name = Column(String(200), nullable=False, index=True)
    slug = Column(String(300), nullable=True)
    acronym = Column(String(50), nullable=True)
    region = Column(String(100), nullable=True)
    logo_url = Column(String(500), nullable=True)
    raw_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    players = relationship("Player", back_populates="team")


class Player(Base):
    __tablename__ = "players"

    id = Column(Integer, primary_key=True)
    source_player_id = Column(String(100), nullable=False, unique=True, index=True)
    nickname = Column(String(200), nullable=False, index=True)
    real_name = Column(String(200), nullable=True)
    nationality = Column(String(100), nullable=True)
    role = Column(String(100), nullable=True)
    image_url = Column(String(500), nullable=True)
    team_id = Column(Integer, ForeignKey("teams.id"), nullable=True)
    raw_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    team = relationship("Team", back_populates="players")


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True)
    username = Column(String(50), unique=True, nullable=False)
    password_hash = Column(String(128), nullable=False)
    avatar_url = Column(String(500), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    posts = relationship("Post", back_populates="author", cascade="all, delete-orphan")
    comments = relationship("Comment", back_populates="author", cascade="all, delete-orphan")
    likes = relationship("Like", back_populates="user", cascade="all, delete-orphan")
    match_comments = relationship("MatchComment", back_populates="author", cascade="all, delete-orphan")
    match_reminders = relationship("MatchReminder", back_populates="user", cascade="all, delete-orphan")
    match_favorites = relationship("MatchFavorite", back_populates="user", cascade="all, delete-orphan")


class Post(Base):
    __tablename__ = "posts"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    title = Column(String(200), nullable=False)
    content = Column(Text, nullable=False)
    image_url = Column(String(500), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    view_count = Column(Integer, default=0)

    author = relationship("User", back_populates="posts")
    comments = relationship("Comment", back_populates="post", cascade="all, delete-orphan")
    likes = relationship("Like", back_populates="post", cascade="all, delete-orphan")

    @property
    def like_count(self):
        return len(self.likes)

    @property
    def comment_count(self):
        return len(self.comments)


class Comment(Base):
    __tablename__ = "comments"

    id = Column(Integer, primary_key=True)
    post_id = Column(Integer, ForeignKey("posts.id"), nullable=False)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    content = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    post = relationship("Post", back_populates="comments")
    author = relationship("User", back_populates="comments")


class Like(Base):
    __tablename__ = "likes"

    id = Column(Integer, primary_key=True)
    post_id = Column(Integer, ForeignKey("posts.id"), nullable=False)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    post = relationship("Post", back_populates="likes")
    user = relationship("User", back_populates="likes")

    __table_args__ = (
        {'sqlite_autoincrement': True},
    )


class MatchComment(Base):
    __tablename__ = "match_comments"

    id = Column(Integer, primary_key=True)
    match_id = Column(Integer, ForeignKey("matches.id"), nullable=False)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    content = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    match = relationship("Match", back_populates="comments")
    author = relationship("User", back_populates="match_comments")


class MatchReminder(Base):
    __tablename__ = "match_reminders"

    id = Column(Integer, primary_key=True)
    match_id = Column(Integer, ForeignKey("matches.id"), nullable=False)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    reminded = Column(Integer, default=0)

    match = relationship("Match", back_populates="reminders")
    user = relationship("User", back_populates="match_reminders")

    __table_args__ = (
        {'sqlite_autoincrement': True},
    )


class MatchFavorite(Base):
    __tablename__ = "match_favorites"

    id = Column(Integer, primary_key=True)
    match_id = Column(Integer, ForeignKey("matches.id"), nullable=False)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    match = relationship("Match", back_populates="favorites")
    user = relationship("User", back_populates="match_favorites")

    __table_args__ = (
        {'sqlite_autoincrement': True},
    )