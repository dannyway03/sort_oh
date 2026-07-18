from __future__ import print_function

import argparse
import os.path
import time

import numpy as np
from tqdm import tqdm

from libs import kalman_tracker
from libs import tracker
# new imports
from libs import visualization


def parse_args():
    """Parse input arguments."""
    parser = argparse.ArgumentParser(description='SORT with occlusion handling demo')
    parser.add_argument('--display', dest='display', help='Display online tracker output (slow) [False]',
                        action='store_true')
    args = parser.parse_args()
    return args


if __name__ == '__main__':
    # train sequences
    sequences = ['MOT17-02-SDP', 'MOT17-04-SDP', 'MOT17-05-SDP', 'MOT17-09-SDP', 'MOT17-10-SDP',
                 'MOT17-11-SDP', 'MOT17-13-SDP']

    phase = 'train'  # 'test'

    conf_trgt = 0.35
    conf_objt = 0.75
    imgFolder = 'images/img_OH_EX_0.2_N_SEP_CONF_TOT_MIN_EXT_%s_%s' % (conf_trgt,
                                                                       conf_objt)  # Occlusion Handling + Area Cost /Extended Separate
    outFolder = 'outputs/trackers/MOT17-train/sort_oh/data'  # 'outputs/output_OH_EX_0.2_N_SEP_CONF_TOT_MIN_%s_%s' % (conf_trgt, conf_objt)
    mot_path = '/home/briox/Software/datasets/MOT17'
    args = parse_args()

    total_time = 0.0
    total_frames = 0

    if not os.path.exists(outFolder):
        os.makedirs(outFolder)

    for seq in sequences:
        kalman_tracker.KalmanBoxTracker.count = 0  # Make zero ID number in the new sequence
        mot_tracker = tracker.Sort_OH()  # create instance of the SORT with occlusion handling tracker
        mot_tracker.seq = seq
        mot_tracker.conf_trgt = conf_trgt
        mot_tracker.conf_objt = conf_objt
        common_path = ('%s/%s/%s' % (mot_path, phase, seq))
        seq_dets = np.loadtxt('%s/yolox-x_080/det.txt' % common_path, delimiter=',')  # load detections
        if phase == 'train':
            seq_gts = np.loadtxt('%s/gt/gt.txt' % common_path, delimiter=',')  # load ground truth

        with open('%s/%s.txt' % (outFolder, seq), 'w') as out_file:
            print("\nProcessing %s." % seq)

            if not os.path.exists('%s/%s' % (common_path, imgFolder)):
                os.makedirs('%s/%s' % (common_path, imgFolder))

            for frame in tqdm(range(int(seq_dets[:, 0].max()))):
                frame += 1  # detection and frame numbers begin at 1
                dets = seq_dets[seq_dets[:, 0] == frame, 2:7]

                # remove dets with low confidence
                for d in reversed(range(len(dets))):
                    if dets[d, 4] < 0.3:
                        dets = np.delete(dets, d, 0)

                dets[:, 2:4] += dets[:, 0:2]  # convert [x1,y1,w,h] to [x1,y1,x2,y2]
                gts = []
                if phase == 'train':
                    gts = seq_gts[seq_gts[:, 0] == frame, 2:7]
                    gts[:, 2:4] += gts[:, 0:2]  # convert [x1,y1,w,h] to [x1,y1,x2,y2]
                total_frames += 1

                start_time = time.time()
                trackers, unmatched_trckr, unmatched_gts = mot_tracker.update(dets, gts)
                cycle_time = time.time() - start_time
                total_time += cycle_time

                # save trackers -> Frame number, ID, Left, Top, Width, Height
                for d in trackers:
                    print('%d,%d,%.2f,%.2f,%.2f,%.2f,1,-1,-1,-1' % (frame, d[4], d[0], d[1], d[2] - d[0], d[3] - d[1]),
                          file=out_file)
                if args.display:
                    visualization.display_details(common_path, imgFolder, frame, dets, gts, trackers,
                                                  unmatched_trckr, unmatched_gts, mot_tracker.trackers)

    # save run result in a file
    with open('%s/summery_%s.txt' % (outFolder, phase), 'w') as sum_file:
        print("Total Tracking took: %.3f for %d frames or %.1f FPS" % (total_time, total_frames,
                                                                       total_frames / total_time),
              file=sum_file)

    print("Total Tracking took: %.3f for %d frames or %.1f FPS" % (total_time, total_frames, total_frames / total_time))
    if visualization.DisplayState.display:
        print("Note: to get real runtime results run without the option: --display")

    print('For TrackEval kpis runpython TrackEval/eval_mot.py --gt_folder datasets/MOT17/train/ \
    --trackers_folder outputs/trackers/MOT17-train/sort_oh/data/ \
    --skip_validation')
