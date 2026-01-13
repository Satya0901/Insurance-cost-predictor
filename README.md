# 🏥 The Price of Health: Predicting Insurance Premiums with AI

### 📖 The Story

Why does one person pay $2,000 a year for insurance while their neighbor pays $40,000? Is it just age, or is there a "hidden logic" to how insurance companies calculate risk?

In this project, I took on the role of a Data Scientist at a digital health startup. My mission was to move away from "gut feelings" and build a transparent, AI-driven engine that could predict annual medical charges with high precision. By analyzing 1,300+ patient profiles, I uncovered the real drivers behind medical costs.

### 🔍 The Investigation (Data Pipeline)

Every good story needs a solid foundation. Before the AI could learn, I had to "clean the lens" through which it sees the world:

1. **Filling the Gaps:** Real-world data is messy. I filled missing ages with the **median** and BMI with the **mean** to ensure the "average" patient profile remained intact.
2. **Translating Language:** AI doesn't understand "Male" or "Smoker." I mapped these to binary code and used **One-Hot Encoding** for regions so the model wouldn't mistakenly think living in the 'Northeast' was mathematically "better" than the 'Southwest.'
3. **Smoothing the Spikes:** Insurance costs are often "skewed"—a few people have massive bills while most have small ones. I applied a **Log Transformation** to the costs, which acts like a "volume knob," bringing the extreme values down so the model could learn the patterns of the average citizen more effectively.

---

### 🏆 The Face-Off: Which Model Rules?

I put three different mathematical "brains" to the test to see which could predict the truth most accurately.

| The Contender | Performance (R²) | Average Error (MAE) | My Take |
| --- | --- | --- | --- |
| **Linear Regression** | 80.4% | $3,885 | The "Simple Thinker." Good for basics, but missed the complex health interactions. |
| **Gradient Boosting** | 86.9% | $2,000 | The "Perfectionist." Very accurate, but slightly slower to train. |
| **Random Forest (Tuned)** | **86.1%** | **$1,978** | **The Champion.** By tuning its depth and "leaf" size, it became our most reliable predictor. |

---

### 💡 The "Aha!" Moments (Insights)

Through this journey, the data told me three vital secrets:

* **The "Smoker's Tax":** Smoking isn't just a health risk; it's the #1 financial risk in this dataset.
* **The Deadly Combo:** A high BMI is manageable, but **High BMI + Smoking** creates a "perfect storm" that causes insurance costs to skyrocket exponentially.
* **The Steady Climb:** Age is the one factor no one escapes; costs rise with a predictable, steady heartbeat every single year.

---

### 🛠️ Look Under the Hood

This project is live! You can interact with the AI yourself to see how your lifestyle impacts your potential premiums.

**The Tech Stack:**

* **Logic:** Python, Scikit-Learn (Random Forest)
* **Optimization:** GridSearchCV (finding the "Sweet Spot" for the model)
* **Interface:** Streamlit (turning a model into a product)

### 🚀 Experience the App

1. **Clone the Mission:** `git clone https://github.com/your-username/insurance-ai.git`
2. **Install the Gear:** `pip install -r requirements.txt`
3. **Launch:** `streamlit run app.py`