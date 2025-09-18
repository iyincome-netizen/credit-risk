from sqlalchemy import create_engine,Column,Integer,String,Float,DateTime
from sqlalchemy.orm import declarative_base,sessionmaker
from datetime import datetime

DB_URL = "sqlite:///./credit_risk.db"
engine = create_engine(DB_URL,future=True)
SessionLocal = sessionmaker(bind=engine,autofulsh=False,autocommit=False)
Base = declarative_base()

class PredictionLog(Base):
    __tablename__ = "prediction_logs"
    id = Column(Integer,primary_key=True,index=True)
    loan_amnt = Column(Float)
    annual_inc = Column(Float)
    dti = Column(Float)
    int_rate = Column(String)
    risk_score = Column(String)
    is_hight_risk = Column(Integer)
    timestamp = Column(DateTime,default=datetime.utcnow)

def creat_tables():
    Base.metadata.create_all(bind=engine)

#check database connection
try:
    engine = create_engine(DB_URL)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = SessionLocal()
    db.execute("SELECT 1")  # Simple query to check the connection
    db.close()
    print("Database connected successfully!")
except Exception as e:
    print(f"Error connecting to database: {e}")
