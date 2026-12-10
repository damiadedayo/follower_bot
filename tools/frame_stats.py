import os, sys, cv2
from follower_bot.hsv_follower import detect_red
print(detect_red(cv2.imread(os.path.expanduser(sys.argv[1]))))
