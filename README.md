# insurance-claims-ml

<div dir="rtl">

חיזוי עלות התביעות השנתית של נהג בביטוח רכב (`annual_claim_cost`, בש"ח) לשנת הפוליסה הקרובה,
רק על סמך מידע שידוע לפני חתימת הפוליסה.

## קבצים

| קובץ | תוכן |
|---|---|
| `notebook.ipynb` | הניתוח המלא: חקר הנתונים, `prepare_data`, הנדסת פיצ'רים, מודלים עם 10-fold CV, עקומת מורכבות, ניתוח שגיאות, ניתוח הוגנות, מודלים סופיים |
| `model.pkl` | pipeline מאומן של **Elastic Net** (עם אינטראקציות זוגיות), כפי שהמטלה דורשת |
| `best_model.pkl` | המודל עם ה-RMSE הנמוך ביותר שלנו: blend של Poisson GLM (0.8) ו-gradient boosting (0.2) |
| `requirements.txt` | חבילות Python וגרסאות |

## התקנה

נדרש Python 3.10 ומעלה (פותח על 3.14).

</div>

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

<div dir="rtl">

יש לשים את `dataset.csv` בתיקיית השורש של הפרויקט (הוא לא נשמר ב-repository).

## הרצה

לפתוח את `notebook.ipynb` ולהריץ את כל התאים (כ-15 דקות על מחשב נייד עם 8 ליבות; רוב הזמן הוא ה-nested
cross-validation של ה-Elastic Net). ההרצה כותבת את `model.pkl` ואת `best_model.pkl`.

כדי לתמחר נהגים חדשים, יש להגדיר את `prepare_data` על ידי הרצת המחברת (סעיפים 1–3), ואז:

</div>

```python
import joblib, pandas as pd
df_test = pd.read_csv("new_drivers.csv")          # אותן עמודות כמו dataset.csv, המטרה לא נדרשת
X = prepare_data(df_test)
y_pred = joblib.load("model.pkl").predict(X)
```

<div dir="rtl">

## סיכום המודל

- **פיצ'רים:** 22 שדות שידועים לפני הפוליסה, ועוד 9 פיצ'רים מהונדסים: אינדיקטורים לערכים חסרים, יחס ניסיון,
  תביעות לשנת רישיון, ק"מ בלילה, גיל צעיר × כוח מנוע, קבוצות גיל וטרנספורמציות לוג. שדות הדליפה
  (`current_premium`, `claim_count`, `at_fault`, `days_to_settlement`, `police_report_filed`) והמזהים לא נכללים.
- **ולידציה:** חלוקה של 80/20 לאימון ובדיקה. בחירת המודל משתמשת ב-10-fold CV על ה-80% בלבד, וההיפר-פרמטרים
  מכווננים ב-`GridSearchCV` מקונן. כל העיבוד המקדים נמצא בתוך ה-`Pipeline` של scikit-learn.
- **תוצאות (RMSE ב-10-fold CV על חלק האימון / RMSE על סט הבדיקה של 20%):**

  | מודל | CV RMSE | Test RMSE |
  |---|---|---|
  | קבוע (ממוצע) | 7,665 | 7,080 |
  | Elastic Net, השפעות עיקריות | 6,779 | 6,260 |
  | Random Forest (`min_samples_leaf=20`) | 6,604 | 6,096 |
  | Elastic Net + אינטראקציות (`model.pkl`) | 6,542 | 6,026 |
  | Poisson GLM + gradient boosting (`best_model.pkl`) | 6,409 | 5,997 |

</div>
