import os
import numpy as np
import scipy
import matplotlib.pyplot as plt

def load_image(filename):
    image = plt.imread(filename).astype(np.float64)
    return image

def load_images(directory):
    """
    :param directory: folder where the images are loaded from
    :return: python list of (image_size x image_size) numpy arrays
    """
    images = []

    for filename in sorted(os.listdir(directory)):
        images.append(load_image(os.path.join(directory, filename)))

    return images

def load_points(directory):
    """
    :param directory: folder where groundtruth / corresponding points are loaded from
    :return: groundtruth_points: python list containing point clouds as numpy arrays
             contour_points: python list containing corresponding points on contour as numpy arrays
    """
    all_segmentation_contours = []
    all_shapes = []
    for filename in sorted(os.listdir(directory)):
        contours_and_points = scipy.io.loadmat(os.path.join(directory, filename))
        segmentation_contour_points = contours_and_points['GroundTruthPoints']
        corresponding_landmark_points = contours_and_points['SelectedCorrespondingPoints']
        all_segmentation_contours.append(segmentation_contour_points)
        all_shapes.append(corresponding_landmark_points.T)

    return all_segmentation_contours, all_shapes

def plot_overview_of_images(images, points):
    fig, axarr = plt.subplots(4, 5)
    for img_index in range(len(images)):
        which_row = int(img_index / 5)
        which_col = img_index % 5
        axarr[which_row][which_col].imshow(images[img_index], cmap=plt.cm.gray, interpolation='none')

        points_x = points[img_index, :, 0]
        points_y = points[img_index, :, 1]

        axarr[which_row][which_col].plot(points_x, points_y, 'rx')

    plt.draw()
    plt.waitforbuttonpress()


def main():

    input_images = load_images('./images/')

    segmentations, corresponding_points = load_points('./contoursAndPoints/')
    corresponding_points = np.asarray(corresponding_points)

    plot_overview_of_images(input_images, corresponding_points)


if __name__ == "__main__":
    main()