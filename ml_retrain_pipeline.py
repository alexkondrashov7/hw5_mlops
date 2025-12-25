
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow import DAG
from airflow.operators.email import EmailOperator
from airflow.operators.empty import EmptyOperator
from datetime import datetime
from sklearn.datasets import load_wine
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from dotenv import load_dotenv
import os
from pathlib import Path
import pandas as pd
import joblib
import requests

load_dotenv("/home/airflow/dags/.env")

MODEL_VERSION = os.getenv("MODEL_VERSION", "v1.0.0")
SAMPLE_N = int(os.getenv("SAMPLE_N", "80"))
METRIC_THRESHOLD = float(os.getenv("METRIC_THRESHOLD", "0.85")) 
AIRFLOW_HOME = os.getenv("AIRFLOW_HOME", str("/home/airflow"))
DATA_DIR = Path(AIRFLOW_HOME)/"data"
MODEL_DIR =Path(AIRFLOW_HOME)/"model"


def extract_sample(**context):
    wine = load_wine(as_frame=True)
    df = wine.frame
    n = min(SAMPLE_N, len(df))
    sample_df = df.sample(n=n, random_state=42).reset_index(drop=True)

    date = context["ds_nodash"]

    csv_path = DATA_DIR / f"wine_sample_{date}.csv"
    sample_df.to_csv(csv_path, index=False)

    context["ti"].xcom_push(key = "csv_path", value = str(csv_path))


def train_model(**context):
    ti = context["ti"]
    csv_path = Path(ti.xcom_pull(key = "csv_path",task_ids = "extract_sample"))
    df = pd.read_csv(csv_path)
    X = df.drop("target", axis = 1)
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train,y_train)

    date = context['ds_nodash']
    path_model = MODEL_DIR/f"model_{MODEL_VERSION}_{date}.joblib"
    joblib.dump(model, path_model)
    context["ti"].xcom_push(key = "model_path", value = str(path_model))

    test_data_path = DATA_DIR/f"test_data.csv"
    pd.concat([X_test.reset_index(drop = True),y_test.reset_index(drop = True)], axis = 1).to_csv(test_data_path,index=False)
    context["ti"].xcom_push(key = "test_data_path", value = str(test_data_path))

def evaluate_model(**context):
    ti = context["ti"]
    model_path = Path(ti.xcom_pull(key = "model_path", task_ids = "train_model"))
    test_path = Path(ti.xcom_pull(key = "test_data_path", task_ids = "train_model"))

    df_test = pd.read_csv(test_path)
    X_test = df_test.drop("target", axis = 1)
    y_test = df_test["target"]
    model = joblib.load(model_path)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test,y_pred)

    is_need_deploy = acc > METRIC_THRESHOLD
    context["ti"].xcom_push(key = "accuracy", value = float(acc))
    context["ti"].xcom_push(key = "should_deploy", value = is_need_deploy)

def choose_branch(**context):
    ti = context["ti"]
    should_deploy = ti.xcom_pull(key="should_deploy", task_ids="eval")
    return "notify_success" if should_deploy else "skip_deploy"

def send_telegram_message(**context):
    ti = context["ti"]
    token = os.getenv("TELEGRAM_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    acc = ti.xcom_pull(key = "accuracy", task_ids = "eval")
    message = f"Новая модель в продакшене! Версия {MODEL_VERSION}. Accuracy на валидации {acc}"
    requests.get(f"https://api.telegram.org/bot{token}/sendMessage?chat_id={chat_id}&text={message}")

with DAG(dag_id="ml_retrain_pipeline",
    start_date=datetime(2025, 1, 1),
    schedule_interval="*/5 * * * *", # каждые 5 мин
    catchup=False) as dag:

    extract = PythonOperator(task_id= "extract_sample", python_callable=extract_sample)
    train = PythonOperator(task_id="train_model", python_callable=train_model)
    evaluate = PythonOperator(task_id="eval", python_callable=evaluate_model)
    branch = BranchPythonOperator(task_id="branch_deploy",python_callable=choose_branch)
    notify = PythonOperator(
    task_id="notify_success",
    python_callable=send_telegram_message)

    skip = EmptyOperator(task_id="skip_deploy")

    extract >> train >> evaluate >> branch
    branch >> notify
    branch >> skip
