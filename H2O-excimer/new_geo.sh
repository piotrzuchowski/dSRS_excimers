#!/bin/bash

# Usage: ./dump_xyz.sh 12.0
# dist = O-O distance in bohr

dist=$1

if [ -z "$dist" ]; then
  echo "Usage: $0 DIST_IN_BOHR"
  exit 1
fi

hshift=$(echo "$dist + 0.9551" | bc -l)

write_xyz () {
  angle=$1
  file="H2O_H2O_${angle}.xyz"

  case $angle in
    0)
      H2_1="-0.4641  1.7483   0.0000"
      ;;
    30)
      H2_1="-0.46410000  1.51407221 -0.87415000"
      ;;
    60)
      H2_1="-0.46410000  0.87415000 -1.51407221"
      ;;
    90)
      H2_1="-0.46410000  0.00000000 -1.74830000"
      ;;
    120)
      H2_1="-0.46410000 -0.87415000 -1.51407221"
      ;;
    150)
      H2_1="-0.46410000 -1.51407221 -0.87415000"
      ;;
    180)
      H2_1="-0.46410000 -1.74803373 -0.03051204"
      ;;
    *)
      echo "Unknown angle $angle"
      exit 1
      ;;
  esac

  cat << EOF > $file
6
H2O-H2O angle=${angle} dist=${dist} bohr
O   0.00000000   0.00000000   0.00000000
H   1.80800000   0.00000000   0.00000000
H   $H2_1
O   $dist         0.00000000   0.00000000
H   $hshift      -0.55140000   1.43380000
H   $hshift      -0.55140000  -1.43380000
EOF

}

for angle in 0 30 60 90 120 150 180; do
  write_xyz $angle
done
