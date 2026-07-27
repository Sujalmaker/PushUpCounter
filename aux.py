import math

def mag(vector):
    # Calculates the magnitude/length of a 2D vector: sqrt(x^2 + y^2)
    return math.sqrt(vector[0]**2 + vector[1]**2)

def calcAngle(p1, p2, p3):
    # 1. Build the vectors using strictly 2D surface coordinates (x, y)
    v1 = [p1.x - p2.x, p1.y - p2.y]
    v2 = [p3.x - p2.x, p3.y - p2.y]
    
    # 2. Calculate the 2D dot product: (x1*x2) + (y1*y2)
    dot_product = (v1[0] * v2[0]) + (v1[1] * v2[1])
    
    # 3. Get the lengths/magnitudes using the 2D mag function
    mag_v1 = mag(v1)
    mag_v2 = mag(v2)
    
    # 4. Calculate the cosine of the angle
    cos_angle = dot_product / (mag_v1 * mag_v2)
    
    # 5. Clamp values to avoid micro floating-point rounding errors outside [-1, 1]
    cos_angle = max(-1.0, min(1.0, cos_angle))
    
    # 6. Convert the inverse cosine (radians) into degrees
    angle = math.acos(cos_angle)
    return math.degrees(angle)


def checkHipStraight(pose_landmarks):
    hipAvg = (calcAngle(
                pose_landmarks[12], 
                pose_landmarks[24], 
                pose_landmarks[26]).__round__(0) + calcAngle(
                pose_landmarks[11], 
                pose_landmarks[23],
                pose_landmarks[25]).__round__(0))/2
    if not (150<=hipAvg<=210):
            return True
    return False

def checkKneesStraight(pose_landmarks):
    kneeAvg = (calcAngle(
                    pose_landmarks[24], 
                    pose_landmarks[26], 
                    pose_landmarks[28]).__round__(0) + calcAngle(
                    pose_landmarks[23], 
                    pose_landmarks[25], 
                    pose_landmarks[27]).__round__(0))/2
    if not (140<=kneeAvg<=210):
         return True
    return False

def checkElbowFlare(pose_landmarks):
    #essentially check if the angle between the sholders and one of the elbows are too high.
    flareAvg = (calcAngle(
                    pose_landmarks[14], 
                    pose_landmarks[12], 
                    pose_landmarks[11]).__round__(0) + calcAngle(
                    pose_landmarks[12], 
                    pose_landmarks[11], 
                    pose_landmarks[13]).__round__(0))/2
    #print(flareAvg)
    if not (60<=flareAvg<=110):
         return True
    return False