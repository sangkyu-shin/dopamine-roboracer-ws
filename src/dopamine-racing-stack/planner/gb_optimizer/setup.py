from setuptools import find_packages, setup
setup(name='gb_optimizer', version='0.0.0', packages=find_packages(),
      data_files=[('share/ament_index/resource_index/packages', ['resource/gb_optimizer']),
                  ('share/gb_optimizer', ['package.xml'])],
      install_requires=['setuptools'], zip_safe=True,
      maintainer='HMCL', maintainer_email='shineejoon@unist.ac.kr', license='MIT',
      description='Runtime publisher for precomputed global racelines',
      entry_points={'console_scripts': [
          'global_trajectory_publisher = gb_optimizer.global_trajectory_publisher:main']})
