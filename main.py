import cv2 as cv
from color_range import color_ranges
from utils import create_mask, clean_mask

target_orange = "orange"
target_black = "black"
target_white = "white"

vid = cv.VideoCapture(0)

while True:
    try:
        res, frame = vid.read()
        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)

        orange_mask = create_mask(hsv, color_ranges[target_orange])
        orange_mask = clean_mask(orange_mask)
        black_mask = create_mask(hsv, color_ranges[target_black])
        black_mask = clean_mask(black_mask)
        white_mask = create_mask(hsv, color_ranges[target_white])
        white_mask = clean_mask(white_mask)

        contoursO, _ = cv.findContours(orange_mask, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
        contoursW, _ = cv.findContours(white_mask, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
        contoursB, _ = cv.findContours(black_mask, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)

        for cnt in contoursO:
            if cv.contourArea(cnt) > 300:
                x,y,w,h = cv.boundingRect(cnt)
                cv.rectangle(frame, (x,y), (x+w, y+h), ((0, 165, 255)), 4)

        for cnt in contoursW:
            if cv.contourArea(cnt) > 300:
                x,y,w,h = cv.boundingRect(cnt)
                cv.rectangle(frame, (x,y), (x+w, y+h), ((255, 255, 255)), 4)

        for cnt in contoursB:
            if cv.contourArea(cnt) > 300:
                x,y,w,h = cv.boundingRect(cnt)
                cv.rectangle(frame, (x,y), (x+w, y+h), ((0, 0, 0)), 4)

        cv.imshow('Capture', frame)

    except:
        pass

    if cv.waitKey(3) & 0xff==ord('q'):
        break

cv.destroyAllWindows()
