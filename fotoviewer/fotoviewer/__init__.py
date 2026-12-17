# iPhones store photos as HEIC. Registering the opener here, when any part of the package is
# imported, lets every Image.open (app, command line tools, tests) read them like JPEGs.
from pillow_heif import register_heif_opener

register_heif_opener()
