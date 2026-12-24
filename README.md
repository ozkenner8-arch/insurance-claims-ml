# insurance-claims-ml

<div dir="rtl">

המודל חוזה כמה נהג יעלה לחברת הביטוח בשנת הפוליסה הקרובה (`annual_claim_cost`, בש"ח), רק לפי מה שידוע לפני שהפוליסה נחתמת.

## קבצים

| קובץ | מה יש בו |
|---|---|
| `notebook.ipynb` | כל העבודה, לפי סעיפי המטלה: חקר הנתונים, `prepare_data`, המודלים וההערכה, הנדסת פיצ'רים, עקומת מורכבות, ניתוח שגיאות, ניתוח הוגנות והמודלים הסופיים |
| `model.pkl` | ה-**Elastic Net** המאומן (עם אינטראקציות), כמו שהמטלה דורשת – **זה המודל לתחרות** |
| `best_model.pkl` | המודל עם ה-RMSE הנמוך ביותר: שילוב של Poisson GLM (0.8) ו-gradient boosting (0.2), להשוואה בלבד |
| `report.pdf` | הדוח (עד 8 עמודים ונספחים) |
| `requirements.txt` | הספריות והגרסאות |

## התקנה

צריך Python 3.10 ומעלה (העבודה נעשתה על 3.14).

</div>

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

<div dir="rtl">

את `dataset.csv` צריך לשים בתיקייה הראשית של הפרויקט (הוא לא נמצא ב-repository).

## הרצה

פותחים את `notebook.ipynb` ומריצים את כל התאים. זה לוקח כרבע שעה, בעיקר בגלל ה-nested cross-validation של ה-Elastic Net. בסוף ההרצה נשמרים `model.pkl` ו-`best_model.pkl`.

כדי לחזות לנהגים חדשים, מריצים את המחברת עד סוף סעיף 3.1 (שם מוגדרת `prepare_data`), ואז:

</div>

```python
import joblib, pandas as pd
df_test = pd.read_csv("new_drivers.csv")          # אותן עמודות כמו dataset.csv, בלי עמודת המטרה
X = prepare_data(df_test)
y_pred = joblib.load("model.pkl").predict(X)
```

<div dir="rtl">

## בקצרה על המודל

- **פיצ'רים:** 22 שדות שידועים לפני הפוליסה, ועוד 9 שבניתי – למשל האם הנהג דיווח ק"מ, ניסיון ביחס לגיל, תביעות לשנת רישיון, ק"מ בלילה, צעיר ברכב חזק וקבוצות גיל. שדות שמדליפים מידע מהעתיד (`current_premium`, `claim_count`, `at_fault`, `days_to_settlement`, `police_report_filed`) והמזהים לא בשימוש.
- **בדיקה:** 20% מהנהגים הופרשו כסט בדיקה. את כל הבחירות עשיתי ב-10-fold CV על 80% הנותרים, ההיפר-פרמטרים של ה-Elastic Net נבחרו ב-nested CV, ו-`min_samples_leaf` של ה-Random Forest בעקומת המורכבות. כל העיבוד המקדים נמצא בתוך ה-`Pipeline`, כך שהוא נלמד רק מנתוני האימון.
- **תוצאות (RMSE):**

  | מודל | CV | סט בדיקה |
  |---|---|---|
  | חיזוי הממוצע | 7,665 | 7,080 |
  | Elastic Net בסיסי | 6,779 | 6,260 |
  | Random Forest (`min_samples_leaf=20`) | 6,604 | 6,096 |
  | Elastic Net עם אינטראקציות (`model.pkl`) | 6,542 | 6,026 |
  | Poisson GLM + gradient boosting (`best_model.pkl`) | 6,409 | 5,997 |

</div>
