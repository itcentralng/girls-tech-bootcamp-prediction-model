from flask import Flask, request, jsonify,render_template
import pickle,requests
import pandas as pd

# 1. Load model
i_model = pickle.load(open("internship_predictor3.pkl", "rb"))
b_model = pickle.load(open("bootcamp_predictor3.pkl", "rb"))
df_cols =[
        'Phone number',
        'Age', 
        'School (if applicable)', 
        'any prior knowledge of your course', 
        'Compulsory Course', 
        'Optional Course',
        'Why are you interested Wordcount', 
        'State of resident',
        'ever participated in this bootcamp before']
cols = ['Phone number', 
        'Age', 
        'School (if applicable)',
       'any prior knowledge of your course', 
       'Compulsory Course',
       'Optional Course',
       'Why are you interested Wordcount',
       'State of resident', 
       'ever participated in this bootcamp before',
]
app = Flask(__name__)
@app.route("/")
def index():
    return render_template("index.html")
@app.route('/send',methods=['GET'])
def send():
    info = {
        "name":"Attahir",
        "phoneNumber":"09012345678",
        "age":25,
        "school":"ABU",
        "priorKnowledge":"Yes",
        "compulsoryCourse":"UI/UX Design",
        "optionalCourse":"Web Development",
        "interestReason":"I want to learn about the web",
        "stateOfResidence":"Gombe",
        "participatedBefore":"no"
        }
    response = requests.post('http://127.0.0.1:5000/predict',json=info)
    return response.json()
@app.route("/predict", methods=["POST"])
def predict():  
    
    if request.method == "POST":
        if request.is_json:
            req_data = request.get_json()
        else:
            req_data = request.form.to_dict()
        values = list(req_data.values())
        data = values[1:]
        x = pd.DataFrame(columns=cols)
        x.loc[0] = data
        x = x.drop('Phone number',axis=1)
        name = values[0]
        x['Age'] = x['Age'].astype(int)
        x['school(if applicable)'] = x['School (if applicable)'].str.lower()
        x['state of resident'] = x['State of resident'].str.lower()
        x['any prior knowledge of your course'] = x['any prior knowledge of your course'].str.capitalize()
        x['ever participated in this bootcamp before'] = x['ever participated in this bootcamp before'].str.capitalize()
        x['Why are you interested Wordcount'] = x['Why are you interested Wordcount'].str.split().str.len()
        print(data)
        bootcamp_prob = b_model.predict_proba(x)
        b_yes = float(bootcamp_prob[0,1])
        bootcamp_pred = b_model.predict(x)
        if bootcamp_pred == 0:
            i_yes = 0.00
        else:
            internship_prob = i_model.predict_proba(x)
            i_yes = float(internship_prob[0,1])
        
        
        return jsonify ({
                        "name": name,
                        "Bootcamp_Chance": f"{b_yes*100:.2f}%",
                        "Internship_Chance": f"{i_yes*100:.2f}%"
                        })
    else:
        return jsonify({"error": "Invalid request method"})

# 4. Run the app
if __name__ == "__main__":
    app.run(debug=True)
