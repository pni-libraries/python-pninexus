#
# (c) Copyright 2018 DESY
#
# This file is part of python-pninexus.
#
# python-pninexus is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 2 of the License, or
# (at your option) any later version.
#
# python-pninexus is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with python-pninexus.  If not, see <http://www.gnu.org/licenses/>.
# ===========================================================================
#
# Created on: Feb 19, 2018
#     Author: Eugen Wintersberger <eugen.wintersberger@desy.de>
#
import unittest
import os
from pninexus import h5cpp
from pninexus.h5cpp.file import AccessFlags
from pninexus import nexus

module_path = os.path.dirname(os.path.abspath(__file__))


basic_file = """
<group name="entry" type="NXentry">
    <group name="instrument" type="NXinstrument">
        <group name="source" type="NXsource">
        </group>

        <group name="undulator" type="NXinsertion_device">
        </group>


    </group>

    <group name="sample" type="NXsample">
    </group>

    <group name="data" type="NXdata">
    </group>

</group>

"""


class XMLTests(unittest.TestCase):

    filename = os.path.join(module_path, "XMLTests.nxs")
    detector_file = os.path.join(module_path, "detector.xml")

    def setUp(self):

        self.file = nexus.create_file(self.filename, AccessFlags.TRUNCATE)
        self.root = self.file.root()

    def tearDown(self):

        self.root.close()
        self.file.close()

    def test_create_from_string(self):

        nexus.create_from_string(self.root, basic_file)

    def test_create_from_file(self):

        nexus.create_from_string(self.root, basic_file)
        instrument = h5cpp.node.get_node(
            self.root, h5cpp.Path("/entry/instrument"))
        nexus.create_from_file(instrument, self.detector_file)
        detector = h5cpp.node.get_node(
            self.root, h5cpp.Path("/entry/instrument/mythen"))

        self.assertEqual(detector.link.path.name, 'mythen')
        self.assertEqual(detector.nodes["description"].read(),
                         "DECTRIS strip detector")

    def test_create_from_file_str(self):

        nexus.create_from_string(self.root, basic_file)
        instrument = h5cpp.node.get_node(
            self.root, "/entry/instrument")
        nexus.create_from_file(instrument, self.detector_file)
        detector = h5cpp.node.get_node(
            self.root, "/entry/instrument/mythen")

        self.assertEqual(detector.link.path.name, 'mythen')
        self.assertEqual(detector.nodes["description"].read(),
                         "DECTRIS strip detector")

    def test_create_from_file_get_group_str(self):

        nexus.create_from_string(self.root, basic_file)
        self.assertTrue(self.root.has_group("/entry/instrument"))
        self.assertTrue(not self.root.has_group("/entry/instrument2"))

        instrument = self.root.get_group("/entry/instrument")
        nexus.create_from_file(instrument, self.detector_file)
        self.assertTrue(self.root.has_group("/entry/instrument/mythen"))
        detector = self.root.get_group("/entry/instrument/mythen")

        self.assertEqual(detector.link.path.name, 'mythen')
        self.assertTrue(
            not self.root.has_group("/entry/instrument/mythen/description"))
        self.assertTrue(
            self.root.has_dataset("/entry/instrument/mythen/description"))
        self.assertTrue(
            not self.root.has_dataset("/entry/instrument/mythen/description2"))
        self.assertEqual(
            self.root.get_dataset(
                "/entry/instrument/mythen/description").read(),
            "DECTRIS strip detector")


nexdatas_file = """
<group name="entry" type="NXentry">
    <group name="data" type="NXdata">
        <field name="counts" type="NX_INT32" signal="1">
            <strategy mode="STEP"/>
            <datasource type="CLIENT" name="counts"/>
        </field>
        <link name="mask">
            <datasource type="PYEVAL" name="mask_link"/>
        </link>
    </group>
</group>
"""


@unittest.skipUnless(nexus.XML_REPORT,
                     "requires libpninexus with xml dialects")
class XMLReportTests(unittest.TestCase):

    filename = os.path.join(module_path, "XMLReportTests.nxs")

    def setUp(self):

        self.file = nexus.create_file(self.filename, AccessFlags.TRUNCATE)
        self.root = self.file.root()

    def tearDown(self):

        self.root.close()
        self.file.close()

    def test_report(self):

        skipped = nexus.create_from_string_with_report(
            self.root, nexdatas_file)
        self.assertEqual(len(skipped), 1)
        self.assertEqual(skipped[0].tag, "link")
        self.assertEqual(skipped[0].path, "/entry/data/mask")
        self.assertEqual(
            skipped[0].reason, "link target provided by a datasource")
        self.assertTrue(skipped[0].xml.startswith('<link name="mask">'))
        counts = self.root.get_dataset("/entry/data/counts")
        self.assertEqual(counts.attributes["signal"].read(), "1")

    def test_nexdatas_dialect(self):

        skipped = nexus.create_from_string_with_report(
            self.root, nexdatas_file, nexus.Dialect.NEXDATAS)
        self.assertEqual([sk.path for sk in skipped], ["/entry/data/mask"])
        counts = self.root.get_dataset("/entry/data/counts")
        self.assertEqual(counts.dataspace.current_dimensions, (0,))
        self.assertEqual(counts.dataspace.maximum_dimensions,
                         (h5cpp.dataspace.UNLIMITED,))
        self.assertEqual(counts.attributes["signal"].read(), 1)

    def test_dialect_names(self):

        nexus.create_from_string_with_report(
            self.root, nexdatas_file, "nexdatas")
        counts = self.root.get_dataset("/entry/data/counts")
        self.assertEqual(counts.attributes["signal"].read(), 1)
        self.assertRaises(
            ValueError, nexus.create_from_string_with_report,
            self.root, nexdatas_file, "unknown")
