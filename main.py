from fastapi import FastAPI, APIRouter
from pydantic import BaseModel
import joblib
import uvicorn

bank_app = FastAPI()

bank_predict = APIRouter(prefix='/predict', tags=['Bank Predict'])

gender_list = ['male']
education_list = ['Bachelor', 'Doctorate', 'High School', 'Master']
ownership_list = ['OTHER', 'OWN', 'RENT']
loan_intent_list = ['EDUCATION', 'HOMEIMPROVEMENT', 'MEDICAL', 'PERSONAL', 'VENTURE']
previous_loan_defaults_on_file_list = ['Yes']



class BankPredict(BaseModel):
    person_age: float
    person_gender: str
    person_education: str
    person_income: float
    person_emp_exp: int
    person_home_ownership: str
    loan_famnt: float
    loan_intent: str
    loan_int_rate: float
    loan_percent_income: float
    cb_person_cred_hist_length: float
    credit_score: int
    previous_loan_defaults_on_file: str


model = joblib.load('model (1).pkl')
scaler = joblib.load('scaler (1).pkl')

@bank_predict.post('/', response_model=dict)
async def predict_bank(bank: BankPredict):
    bank_dict = bank.dict()

    person_gender = bank_dict.pop('person_gender')
    person_gender_1_0 = [1 if person_gender == i else 0 for i in gender_list]

    person_education = bank_dict.pop('person_education')
    person_education_1_0 = [
         1 if person_education == i else 0 for i in education_list

    ]

    person_home_ownership = bank_dict.pop('person_home_ownership')
    person_home_ownership_1_0 = [
        1 if person_home_ownership == i else 0 for i in ownership_list

    ]

    loan_intent = bank_dict.pop('loan_intent')
    loan_intent_1_0 = [
        1 if loan_intent == i else 0 for i in loan_intent_list

    ]

    previous_loan_defaults_on_file = bank_dict.pop('previous_loan_defaults_on_file')
    previous_loan_defaults_on_file_1_0 = [
         1 if previous_loan_defaults_on_file == i else 0 for i in previous_loan_defaults_on_file_list

    ]

    bank_data = (list(bank_dict.values()) + person_gender_1_0 + person_education_1_0 + person_home_ownership_1_0
     + loan_intent_1_0 + previous_loan_defaults_on_file_1_0)

    scaler_data = scaler.transform([bank_data])
    pred = model.predict(scaler_data)[0]
    answer = 'Approve' if pred == 1 else 'Rejected'
    return {'Answer': answer}


bank_app.include_router(bank_predict)

if __name__ == '__main__':
    uvicorn.run(bank_app, host='127.0.0.1', port=8003)