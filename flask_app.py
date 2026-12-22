from flask import Flask, render_template, request
import pickle

classifier_model = pickle.load(open('classifier_model.pkl', 'rb'))

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def predict_sales_view():
    if request.method == 'GET':
        return render_template("customer_form.html")
    else:
        g = request.form['Gender']
        a = float(request.form['Age'])
        t = float(request.form['Tenure'])
        m = float(request.form['MonthlyCharges'])
        to = float(request.form['TotalCharges'])
        p = request.form['PaymentMethod']
        c = request.form['ContractType']
        i = request.form['InternetService']
        s = request.form['StreamingServices']
        te = request.form['TechSupport']


        input_feature = [[g, a, t, m, to, p, c, i, s, te]]
        prediction = int(classifier_model.predict(input_feature)[0])
        result = "Yes" if prediction == 1 else "No"

        return render_template("result.html", predicted_churn=result)

if __name__ == '__main__':
    app.run(debug=True)