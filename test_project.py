from project import calculate_score, predict_risk, generate_tips

# Test: calculate_score
def test_calculate_score_high_score():
    score, _ = calculate_score(screen_time=2, social_media=1, sleep_hours=8, mood=8)
    assert 90 <= score <= 100

def test_calculate_score_low_score():
    score, _ = calculate_score(screen_time=8, social_media=5, sleep_hours=3, mood=2)
    assert 0 <= score <= 50

def test_calculate_score_bounds():
    score, _ = calculate_score(screen_time=0, social_media=0, sleep_hours=10, mood=10)
    assert score <= 100
    assert score >= 0

# Test: predict_risk
def test_predict_risk_low():
    assert predict_risk(85) == "🟢 Low Risk"

def test_predict_risk_medium():
    assert predict_risk(65) == "🟡 Moderate Risk"

def test_predict_risk_high():
    assert predict_risk(40) == "🔴 High Burnout Risk"

# Test: generate_tips
def test_generate_tips_high_usage():
    tips = generate_tips(screen_time=7, social_media=5, sleep_hours=4, mood=3)
    assert len(tips) >= 3

def test_generate_tips_balanced():
    tips = generate_tips(screen_time=2, social_media=1, sleep_hours=8, mood=9)
    assert tips == ["You're doing well! Keep up the balance."]